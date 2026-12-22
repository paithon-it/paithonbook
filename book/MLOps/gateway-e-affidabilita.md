---
titolo_ricerca: "Gateway per LLM: rate limit, retry e routing"
descrizione: "Come si protegge un servizio che usa modelli di linguaggio: limiti
  di richieste, tentativi ripetuti, scelta del modello, osservabilità e prove di
  guasto."
---
# Davanti ai modelli: limitare, ritentare, instradare

Una centrale di commutazione della rete interurbana AT&T, a New York, ebbe un
guasto il pomeriggio del 15 gennaio 1990 e reagì esattamente come era stata
progettata per reagire: si fermò per qualche secondo, ripristinò il suo stato e,
tornata in servizio, lo comunicò alle centrali vicine. Fu proprio quel messaggio
a far cadere le centrali che lo ricevevano. Un aggiornamento installato a
dicembre aveva lasciato nel programma un'istruzione fuori posto, un `break` del
linguaggio C, che fa uscire da un blocco di codice prima del tempo. A causa di
quell'istruzione, una centrale che riceveva due messaggi a pochi millisecondi
l'uno dall'altro corrompeva i propri dati, se ne accorgeva e si riavviava;
tornata in servizio, lo comunicava a sua volta alle vicine. Per circa nove ore
le 114 centrali telefoniche della rete si trasmisero il riavvio l'una all'altra,
e in quelle ore quasi metà delle chiamate interurbane della compagnia non andò a
buon fine.

Il difetto stava nel codice che doveva servire a riprendersi dai guasti: il
meccanismo pensato per contenere un problema locale divenne il mezzo con cui il
problema si propagò a tutta la rete.

Un'applicazione che usa modelli linguistici raramente comunica con un modello
solo, e quasi mai lo fa direttamente. Fra l'applicazione e i modelli c'è un
**gateway**, un punto di accesso unico da cui passano tutte le chiamate. Dietro
il gateway stanno i modelli, che possono essere repliche proprie o servizi di
terzi raggiunti attraverso la rete. Il gateway svolge quattro funzioni: decide
chi può inviare richieste e in quale quantità, stabilisce che cosa fare quando
un modello non risponde, sceglie a quale modello inviare ciascuna richiesta e
registra ciò che accade.

Il limite sulle richieste, i ritentativi e il ripiego su un altro modello sono
meccanismi di difesa e di recupero, come lo era il riavvio delle centrali
telefoniche. Il caso di AT&T mostra perché vanno progettati con cura: quando
sbagliano, il loro errore si moltiplica invece di restare circoscritto, ed è
proprio da guasti di questo tipo che un gateway deve difendersi.

## Chi passa, e quanto

Un servizio con capacità finita deve difendersi da chi invia troppe richieste,
anche quando lo fa in buona fede: è il caso, ad esempio, di un programma che per
un errore ripete la stessa chiamata senza fermarsi. Il **limite di frequenza**
(*rate limit*) stabilisce quanto può chiedere ciascun cliente. Per un
modello linguistico il limite si esprime in due unità, le richieste al minuto e
i token al minuto, perché una richiesta da dieci token e una da centomila non
hanno lo stesso costo.

`````{tab} Elementare

All'ingresso di un museo c'è un distributore che stampa un biglietto ogni sei
secondi e ne tiene al massimo cinquanta in pila. Chi arriva prende dalla pila un
biglietto per ogni persona del suo gruppo; se nella pila non ce ne sono
abbastanza, aspetta che la macchina ne stampi altri.

Il distributore ottiene due risultati insieme. Il primo è che, su un periodo
lungo, non entra più di un visitatore ogni sei secondi, perché la macchina non
stampa più in fretta di così. Il secondo è che sono permesse le raffiche, cioè
gli ingressi di molte persone in pochi istanti, purché prima ci sia stato un
periodo di calma: se il museo è rimasto tranquillo per un po’, la pila è piena,
e una scolaresca di cinquanta ragazzi entra tutta insieme senza aspettare.
[L'altezza della pila stabilisce quanto può essere grande una raffica, il ritmo
della stampa quante persone entrano in media, e le due grandezze si regolano
separatamente]{.pt-matita}.

Con i modelli i biglietti sono token, e c'è una complicazione: di quanti token
avrà bisogno una richiesta si sa solo in parte. I token del testo in entrata si
contano prima di inviarlo; quelli della risposta no, perché la risposta non è
ancora stata scritta. Si prendono allora dalla pila i biglietti necessari alla
risposta più lunga permessa, e a risposta finita si restituiscono quelli
avanzati. È una scelta prudente, ma ha un inconveniente: chi dichiara di voler
ricevere risposte lunghissime tiene bloccati biglietti che non userà, e chi
arriva dopo trova la pila più bassa del necessario.

Resta da decidere a chi appartengono i biglietti. Con un unico distributore per
tutti, una scuola che manda cinquecento ragazzi svuota la pila e le famiglie
restano fuori, perché i biglietti vanno a chi ne chiede di più. Per questo ogni
gruppo ha un distributore suo, con la sua pila, e chi esagera svuota soltanto
quella.

Il distributore conta gli ingressi, e non sa quanto a lungo i visitatori restino
dentro: una scolaresca che si ferma tre ore occupa le sale più di cento turisti
di passaggio. Per questo molti musei aggiungono un secondo limite, sul numero di
persone presenti nello stesso momento. Chi esce libera un posto per chi aspetta
fuori; così, quando le sale si svuotano lentamente, anche alla porta si entra
più lentamente, senza che nessuno debba modificare il distributore.

`````

`````{tab} Superiore

Il **token bucket** (letteralmente, secchio di gettoni) è definito da una
capienza $b$ e da un tasso di ricarica $r$. Il suo stato è il livello
$s \in [0, b]$, che cresce con $\dot s = r$ finché non raggiunge $b$. Una
richiesta di costo $\kappa$ è ammessa se $s \ge \kappa$, e in tal caso
$s \leftarrow s - \kappa$. Da questa definizione segue la garanzia che ha reso
il token bucket il meccanismo standard del controllo di traffico: su qualunque
intervallo di durata $\Delta t$ il costo ammesso non supera $b + r\,\Delta t$.
[Il tasso medio è quindi limitato da $r$ e la raffica da $b$, e le due grandezze
si scelgono indipendentemente]{.pt-matita}. Un contatore a finestra fissa non
offre questa garanzia: con finestre da un minuto, i sessanta secondi a cavallo
del confine fra due finestre possono ammettere il doppio del limite.

Per un modello linguistico il costo di una richiesta è
$\kappa = N_{\text{in}} + N_{\text{out}}$ token, dove $N_{\text{in}}$ è noto
all'arrivo e $N_{\text{out}}$ solo alla fine. Il gateway preleva allora
$N_{\text{in}} + N_{\text{max}}$, dove $N_{\text{max}}$ è il tetto dichiarato
della risposta, e al termine restituisce $N_{\text{max}} - N_{\text{out}}$.

La restituzione indebolisce la garanzia. Il limite $b + r\,\Delta t$ vale sui
prelievi netti, cioè al netto di quanto restituito. Il costo reale delle
richieste ammesse nell'intervallo può superarlo al massimo di un termine pari
agli avanzi delle prenotazioni ancora aperte all'inizio dell'intervallo, perché
questi avanzi, appena restituiti, possono rientrare sotto forma di altre
richieste. Il tasso medio resta comunque limitato da $r$.

Il prelievo del maggiorante ha poi due conseguenze. La prima è una
sottoutilizzazione pari ai token riservati e non usati, tanto più grande quanto
più $N_{\text{max}}$ supera la lunghezza delle risposte reali. La seconda è
che una richiesta con $N_{\text{in}} + N_{\text{max}} > b$ non viene mai
ammessa, per cui la capienza va dimensionata sul contesto più lungo che si
vuole servire. Di solito si applicano due secchi in serie, uno sulle richieste
e uno sui token, per ciascun cliente e per ciascun modello. Chi viene respinto
riceve un codice che segnala il rifiuto (in HTTP il 429, *too many requests*)
e l'indicazione di quando riprovare.

Il secchio per cliente realizza l'isolamento fra i clienti. In sua assenza la
capacità condivisa si ripartisce in proporzione a quanto ciascuno chiede, e
quindi favorisce chi chiede di più: un cliente in errore che invia richieste
senza sosta degrada il servizio di tutti gli altri.

Limitare il tasso, però, non basta, perché con un LLM una richiesta lunga
occupa il server molto più a lungo di una breve. Si aggiunge allora un limite
$L_{\max}$ sul numero di richieste in volo, cioè ammesse e non ancora concluse.
Per la legge di Little, la stessa che in {doc}`Quante repliche
accendere </MLOps/capacita-e-costo>` fornisce il valore bersaglio
dell'autoscaler, il tasso medio ammesso è al massimo $L_{\max}/W$, dove $W$ è
la permanenza media di una richiesta. Quando il server rallenta, $W$ cresce e
il limite ammette meno richieste. Le richieste oltre il limite vengono respinte
subito invece di essere accodate (**load shedding**), così che la coda non
cresca nel momento in cui la capacità manca.

`````

## Quando un modello non risponde

Il secondo compito del gateway, decidere che cosa fare quando un modello non
risponde, è il più delicato. Un modello può non rispondere per molte ragioni:
una replica caduta, un fornitore sovraccarico, una rete che perde pacchetti. La
reazione istintiva è riprovare, inviando di nuovo la richiesta con un
**ritentativo** (*retry*). Il ritentativo ripara un guasto isolato, ma aggrava
un guasto da sovraccarico, a meno che qualcuno non limiti il numero dei
tentativi. La differenza sta tutta nel modo in cui i tentativi ripetuti si
sommano al traffico nuovo.

`````{tab} Elementare

Il lunedì alle otto lo studio del medico apre le prenotazioni, e le raccoglie
con la segreteria telefonica: il paziente lascia un messaggio, e l'impiegata
richiama i pazienti uno alla volta, nell'ordine in cui hanno chiamato. Chi non
viene richiamato entro un quarto d'ora pensa che il suo messaggio sia andato
perso, e ne lascia un altro. Di per sé riprovare funziona: se un messaggio si è
davvero perso, il secondo arriva.

Alle otto, però, chiama mezzo quartiere, e l'impiegata non riesce a richiamare
tutti entro un quarto d'ora. Quasi tutti, allora, lasciano un secondo messaggio,
poi un terzo, e i messaggi in segreteria non corrispondono più ai pazienti: sono
i pazienti moltiplicati per i tentativi di ciascuno. L'impiegata richiama in
ordine, e passa la mattina a rispondere a messaggi vecchi, lasciati da persone
che nel frattempo ne hanno lasciati altri due, o che hanno perso la pazienza e
si sono rivolte altrove. Alle nove quasi nessun paziente nuovo chiama più,
eppure la segreteria è ancora piena: la ressa continua, alimentata dai messaggi
ripetuti.

Le difese spettano in parte a chi chiama e in parte allo studio. Chi chiama può
aspettare prima di riprovare, e aspettare ogni volta di più: un quarto d'ora,
poi mezz'ora, poi un'ora. Le attese non devono scadere tutte nello stesso
minuto, altrimenti alle otto e un quarto tutti richiamano insieme e la ressa
ricomincia: per questo ciascuno rende un po’ casuale la propria attesa.

Lo studio, dal canto suo, può fissare un tetto ai messaggi ripetuti: quando
superano uno ogni dieci messaggi nuovi, la segreteria smette di registrarli,
perché oltre quel punto ripetere non aiuta nessuno. Se poi la segreteria resta
piena troppo a lungo, può rispondere con un avviso che chiude subito la
chiamata, «prenotazioni sospese fino alle dieci», senza registrare niente. Alle
dieci lascia passare un solo messaggio: se l'impiegata riesce a richiamare chi
l'ha lasciato, la segreteria riapre; altrimenti rimette l'avviso.

L'ultimo rimedio spetta all'impiegata. Richiamare per un messaggio che il
paziente ha già ripetuto, o che ha lasciato chi si è rivolto altrove, è lavoro
che non serve a nessuno. Se ogni messaggio riportasse l'ora oltre la quale non
vale più, l'impiegata salterebbe quelli scaduti, e la segreteria si svuoterebbe
in fretta.

`````

`````{tab} Superiore

Siano $p$ la probabilità che un tentativo fallisca, per un errore o per la
scadenza del timeout, e $k$ il numero massimo di ritentativi. Se i tentativi
falliscono in modo indipendente, il numero atteso di tentativi per richiesta è

$$
A = \sum_{i=0}^{k} p^{\,i} = \frac{1 - p^{k+1}}{1 - p},
$$

che vale circa 1 per $p$ piccolo e tende a $k + 1$ per $p \to 1$. Il carico
offerto al server, pari al tasso $\lambda$ delle richieste nuove moltiplicato
per il numero atteso di tentativi, è quindi $A\lambda$. In un guasto isolato,
con $p$ piccolo e indipendente dal carico, il ritentativo ha un costo
trascurabile e recupera quasi tutte le richieste. In un guasto da sovraccarico,
invece, $p$ dipende dal carico stesso: più tentativi allungano la coda, una
coda più lunga fa scadere più tentativi, e i tentativi scaduti ne generano
altri. Si tratta di una retroazione positiva, che con $k = 3$ può arrivare a
quadruplicare il carico nel momento in cui la capacità manca, e che può
mantenere il sistema in sovraccarico anche dopo che la causa scatenante è
scomparsa.

Questo fenomeno prende il nome di **guasto metastabile**
{cite}`bronson2021metastable`: allo stesso carico nominale il sistema ha due
equilibri, e una perturbazione transitoria lo sposta da quello buono a quello
cattivo. Nell'equilibrio cattivo il server lavora a pieno regime, ma quasi tutto
il suo lavoro va a tentativi che il cliente ha già abbandonato: il goodput è
prossimo a zero mentre il throughput è al massimo.

Le difese agiscono sui termini di $A$ e sull'anello di retroazione. La prima è
l'attesa esponenziale fra i tentativi con una componente casuale, detta
**backoff** con *jitter*: prima del ritentativo $i \ge 1$ si attende un tempo
uniforme in $[0, \min(t_{\max}, t_0 2^{i-1})]$, dove $t_0$ è l'attesa di base e
$t_{\max}$ il tetto. La crescita esponenziale distribuisce nel tempo il carico
dei ritentativi, e la componente casuale ne decorrela gli istanti: senza di
essa, i clienti che hanno fallito insieme ritentano insieme, e ricreano il picco
a ogni scadenza. Questa variante, con l'attesa interamente casuale, si chiama
*full jitter*.

Nel confronto di Brooker le tre varianti con una componente casuale risultano
tutte migliori di quella che ne è priva. Fra queste tre la peggiore è quella che
tiene fissa metà dell'attesa (l’*equal jitter*), mentre fra il full jitter e il
*decorrelated jitter*, che allarga l'intervallo a partire dall'attesa
precedente, la scelta resta aperta {cite}`brooker2015backoff`. Se il server ha
risposto 429 indicando quando riprovare, con l'intestazione `Retry-After`,
quell'indicazione ha la precedenza sul backoff.

La seconda difesa è un **budget di ritentativi**, ad esempio non più del 10%
delle richieste nuove, applicato con un token bucket. Un budget così impone in
media $A \le 1{,}1$ qualunque sia $p$, a meno di una raffica pari alla capienza
del secchio, e spezza l'anello di retroazione. Lo si tiene separato per
destinazione e per cliente, perché un budget unico permetterebbe a un solo
cliente in errore di consumarlo tutto.

La terza difesa è il **circuit breaker** {cite}`nygard2007release`, che osserva
il tasso di errore delle chiamate verso una destinazione. Quando il tasso
supera una soglia, il circuit breaker passa allo stato *aperto* e fa fallire
subito ogni chiamata senza inoltrarla; dopo un intervallo ne lascia passare una
sola (stato *semiaperto*), e torna *chiuso* se questa va a buon fine. In questo
modo toglie carico a chi è già in difficoltà, e restituisce l'errore nel giro
di millisecondi invece che allo scadere di un timeout.

L'ultima difesa sta dal lato del server. Se ogni richiesta porta con sé la
propria scadenza, e il server scarta senza eseguirle quelle già scadute (la
*propagazione della scadenza*), scompare il lavoro svolto per nessuno, che è ciò
che alimenta la metastabilità.

Per un modello generativo il timeout si fissa sul TTFT e sulla pausa massima fra
un token e il successivo, non sulla durata totale. Una risposta lunga richiede
per sua natura molto tempo, e un timeout sulla durata totale la interromperebbe
regolarmente, trasformando una risposta sana in un ritentativo che ripete il
prefill da capo. C'è poi un vincolo sul momento in cui si può ritentare: una
chiamata che genera testo non si può ripetere in modo trasparente quando i primi
token sono già arrivati all'utente, per cui il ritentativo va fatto prima del
primo token, oppure il sistema deve saper riprendere lo stream interrotto.
Ritentare una richiesta che il server stava già generando, infine, fa sostenere
il costo due volte: il lavoro del primo tentativo va sprecato e, presso un
fornitore esterno, si pagano anche i suoi token.

`````

La differenza fra un ritentativo che recupera il servizio e uno che lo affossa
si vede simulando un guasto di dieci secondi. Un modello smaltisce 100 tentativi
al secondo e riceve 80 richieste nuove al secondo; ogni cliente aspetta due
secondi, poi rinuncia e, a seconda della politica adottata, ritenta. Dal
trentesimo al quarantesimo secondo il modello non risponde a nessuno. Il modello
serve i tentativi partendo dalla testa della fila, e non sa chi ha smesso di
aspettare, tranne che nell'ultima politica della simulazione, quella che scarta
i tentativi scaduti.

```python
from collections import deque

CAPACITA = 100.0        # tentativi al secondo che il modello smaltisce
ARRIVI = 80.0           # richieste nuove al secondo
PAZIENZA = 2.0          # dopo due secondi senza risposta il cliente lascia perdere
PASSO = 0.1             # la simulazione avanza a decimi di secondo
GUASTO = (30.0, 40.0)   # dieci secondi in cui il modello non risponde a nessuno

def simula(nome, ritenta=0, budget=0.0, scarta_scadute=False):
    coda = deque()      # gruppi di tentativi: [partiti alle, quanti, tentativo, abbandonati]
    utili = [0.0] * 340 # risposte arrivate a qualcuno che aspettava ancora, per secondo
    scorta = budget * ARRIVI * 10       # il secchio dei ritentativi: dieci secondi di scorta
    for k in range(3400):
        ora = k * PASSO
        coda.append([ora, ARRIVI * PASSO, 0, False])
        scorta = min(scorta + budget * ARRIVI * PASSO, budget * ARRIVI * 10)
        # chi aspetta da troppo lascia perdere e, se può, ritenta subito
        nuovi = []
        for g in coda:
            if not g[3] and ora - g[0] > PAZIENZA:
                g[3] = True
                if g[2] < ritenta:
                    quanti = g[1] if budget == 0 else min(g[1], scorta)
                    scorta -= quanti if budget else 0.0
                    if quanti > 0:
                        nuovi.append([ora, quanti, g[2] + 1, False])
        coda.extend(nuovi)
        # il modello lavora dalla testa della fila, e non sa chi ha lasciato perdere
        lavoro = 0.0 if GUASTO[0] <= ora < GUASTO[1] else CAPACITA * PASSO
        while lavoro > 1e-9 and coda:
            g = coda[0]
            if scarta_scadute and g[3]:
                coda.popleft()          # la scadenza viaggia con la richiesta: si butta
                continue
            fatto = min(g[1], lavoro)
            lavoro -= fatto
            g[1] -= fatto
            if not g[3]:
                utili[int(ora)] += fatto
            if g[1] <= 1e-9:
                coda.popleft()
    finestra = lambda a, b: sum(utili[a:b]) / (b - a)
    print(f"{nome:<32}{finestra(0, 30):7.1f}{finestra(40, 70):7.1f}"
          f"{finestra(70, 130):8.1f}{finestra(280, 340):8.1f}{sum(g[1] for g in coda):9.0f}")

print(f"{'politica':<32}{'prima':>7}{'0-30s':>7}{'30-90s':>8}{'4-5min':>8}{'in fila':>9}")
simula("non ritenta")
simula("ritenta, fino a 3 volte", ritenta=3)
simula("ritenta, budget del 10%", ritenta=3, budget=0.1)
simula("ritenta, scadute scartate", ritenta=3, scarta_scadute=True)
```

```text
politica                          prima  0-30s  30-90s  4-5min  in fila
non ritenta                        80.0    0.0    80.3    80.0        0
ritenta, fino a 3 volte            80.0    0.0     0.0     0.0    68192
ritenta, budget del 10%            80.0    0.0    38.4    80.0        0
ritenta, scadute scartate          80.0   89.5    80.0    80.0        0
```

Le colonne riportano le risposte utili al secondo, cioè le risposte arrivate a
qualcuno che le aspettava ancora, in diverse finestre di tempo: prima del
guasto, nei trenta secondi dopo la sua fine, fra trenta e novanta secondi dopo,
e fra quattro e cinque minuti dopo. L'ultima colonna riporta quanti tentativi
restano in fila quando la simulazione si ferma.

Senza ritentativi il servizio si riprende da solo. Alla fine del guasto ci sono
in fila ottocento tentativi, e il modello li smaltisce con un margine di venti
al secondo, la differenza fra i cento che può servire e gli ottanta che
arrivano. Finché la fila corrisponde a più di due secondi d'attesa, cioè per
una trentina di secondi, il modello lavora a vuoto: ogni risposta arriva a
qualcuno che ha già rinunciato. Poi le risposte utili tornano a ottanta al
secondo.

[Con tre ritentativi, invece, il servizio non si riprende più]{.pt-matita}
({numref}`fig-tempesta-che-resta`). Ogni richiesta che trova la fila lunga
scade, e scadendo genera un nuovo tentativo, fino a quattro tentativi in tutto:
al modello arrivano così 320 tentativi al secondo, contro una capacità di 100.
La fila cresce senza fine (68.192 tentativi quando la simulazione si ferma), il
modello lavora al massimo e le risposte utili restano a zero, anche se il guasto
è finito da cinque minuti. È lo stato che si chiama metastabile: la causa è
scomparsa, ma il sistema resta bloccato in una condizione che si alimenta da
sola, e ci resta finché qualcuno non disattiva i ritentativi o non riduce il
traffico.

Si noti che il sistema era esposto al rischio ben prima degli ottanta arrivi al
secondo. Con tre ritentativi ogni richiesta può diventare quattro tentativi, e
quindi basta che le richieste nuove superino le 25 al secondo perché un guasto
abbastanza lungo porti i tentativi oltre la capacità: 25 richieste per quattro
tentativi fanno 100.

```{figure} ../figures/tempesta-che-resta.svg
:name: fig-tempesta-che-resta
:alt: "Un grafico che si scopre da sinistra a destra lungo centocinquanta secondi, con una fascia ocra fra il trentesimo e il quarantesimo, il guasto, e una linea tratteggiata nera a cento, la capacità. Prima del guasto una linea teal e una terracotta stanno sovrapposte a ottanta risposte utili al secondo. Durante il guasto scendono entrambe a zero. Dopo, la teal, senza ritentativi, resta a zero per una trentina di secondi e poi torna a ottanta; la terracotta, con tre ritentativi, resta a zero fino in fondo, mentre una linea terracotta tratteggiata, i tentativi che arrivano al modello, sale oltre i trecento al secondo e non scende più, più del triplo della capacità."
:width: 100%

Lo stesso guasto di dieci secondi con due politiche diverse. Senza ritentativi
il modello smaltisce la fila di chi non aspetta più e torna a servire; con tre
ritentativi ogni richiesta scaduta ne genera un'altra, e anche molto tempo dopo
la fine del guasto i tentativi in arrivo restano oltre il triplo della capacità
e le risposte utili a zero.
```

Il tetto del 10% ai ritentativi, il cosiddetto *budget*, spezza il circolo. Dopo
una prima raffica, che consuma la scorta di ritentativi messa da parte prima del
guasto, i ritentativi sono in media otto al secondo, il carico resta sotto la
capacità e la fila si svuota. Si svuota però più lentamente che senza
ritentativi (38,4 risposte utili al secondo fra trenta e novanta secondi dopo il
guasto, contro 80,3), perché anche i ritentativi permessi aggiungono lavoro.

D'altra parte, il vantaggio di ritentare almeno un poco si vede quando un
tentativo fallisce per caso e non per sovraccarico, un evento che la
simulazione non prevede: in quel caso il secondo tentativo va quasi sempre a
buon fine, mentre senza ritentativi la risposta andrebbe persa. Nella
simulazione mancano anche l'attesa crescente fra un tentativo e il successivo e
il rifiuto immediato delle chiamate verso un modello in difficoltà; entrambi
cambierebbero questi risultati, la prima distribuendo i ritentativi nel tempo,
il secondo fermandoli quasi tutti prima che raggiungano il modello.

La politica migliore è scartare i tentativi scaduti. Il modello non dedica
nemmeno un istante a chi non aspetta più, i ritentativi trovano la fila corta, e
nei trenta secondi dopo il guasto le risposte utili sono 89,5 al secondo, più
delle ottanta richieste nuove che arrivano. Oltre alle richieste nuove, infatti,
il modello serve con il suo margine di venti al secondo anche i ritentativi di
chi era rimasto senza risposta durante il guasto e aspetta ancora.

## A quale modello

Il terzo compito del gateway nasce dal fatto che i modelli hanno costi diversi
e non sanno fare le stesse cose. Inviare tutte le richieste al modello più
grande è la scelta più sicura e la più costosa; inviarle tutte al più piccolo è
la più economica e la più rischiosa. Fra i due estremi c'è l’**instradamento**
(*routing*), che decide richiesta per richiesta quale modello deve rispondere.
Accanto all'instradamento c'è una funzione che gli somiglia ma che non va
confusa con esso, il **ripiego** (*fallback*), che stabilisce dove inviare la
richiesta quando il modello che doveva rispondere non risponde. Dentro un
agente la stessa scelta si fa passo per passo, e la si valuta sul compito
intero: è la parte del {doc}`conto di un compito </Harness/il-conto>` che
riguarda l'agente. Qui la si esamina dal punto di vista del gateway.

`````{tab} Elementare

Al pronto soccorso chi entra non va subito dal medico. Prima passa dal triage:
un infermiere, in due minuti, osserva il paziente, gli fa qualche domanda e gli
assegna un colore, e il colore stabilisce dove andrà. I casi semplici vanno
all'ambulatorio veloce, dove un medico generico li risolve in fretta; i casi
seri vanno dallo specialista, che costa di più e ha meno tempo. Il triage costa
poco, ma decide prima di sapere, sulla base di pochi segni, e ogni tanto
sbaglia: un codice verde che nascondeva un infarto, un codice rosso per un
attacco di panico.

C'è anche un'altra organizzazione possibile, che somiglia al triage ma procede
al contrario. Tutti i pazienti passano prima dall'ambulatorio veloce, dove il
medico generico prova a risolvere il caso; se capisce che il caso va oltre le
sue competenze, manda il paziente dallo specialista. La decisione arriva dopo
una visita, ed è quindi più informata, e lo specialista vede solo i casi
difficili. In cambio, chi arriva allo specialista ha pagato due visite e ha
aspettato due volte.

Ad esempio, supponiamo che il generico costi un decimo dello specialista e
risolva otto casi su dieci. Cento pazienti costano allora cento visite dal
generico, che valgono quanto dieci visite dallo specialista, più venti visite
dallo specialista per i casi che il generico non ha risolto. Il totale equivale
a trenta visite dallo specialista, meno di un terzo delle cento che
servirebbero mandando tutti da lui. [Questa organizzazione conviene finché il
generico sa riconoscere i casi che non sa risolvere]{.pt-matita}: un generico
che si crede bravo e non manda mai nessuno dallo specialista costa poco, ma
sbaglia molto.

Resta infine il caso in cui lo specialista manca: il turno salta o il reparto
chiude, e il paziente va mandato in un altro ospedale. Qui il criterio della
scelta diventa la disponibilità, e non più la difficoltà del caso. L'altro
ospedale ha i suoi protocolli, i suoi moduli e le sue abitudini, per cui il
paziente sarà curato, ma non allo stesso modo. Se nessuno ha mai provato a
trasferirvi un paziente, il giorno in cui serve si scopre che il numero di
telefono del reparto era sbagliato. Inoltre l'altro ospedale, che di colpo
riceve anche i pazienti del primo, rischia di chiudere a sua volta. E se i due
ospedali dipendono dallo stesso centralino, quando il centralino si ferma si
fermano entrambi.

`````

`````{tab} Superiore

Siano $m_1, \dots, m_J$ modelli ordinati per costo crescente, $c_1 < \dots <
c_J$. Un **router** è una funzione $\pi(x)$ che sceglie il modello prima di
interrogarne alcuno, sulla base delle sole caratteristiche della richiesta.
RouteLLM {cite}`ong2025routellm` addestra router di questo tipo per il caso di
due modelli, uno forte e uno debole: da dati di preferenza umana stima la
probabilità che la risposta del modello forte venga preferita, e instrada la
richiesta al forte quando la stima supera una soglia. Al variare della soglia
si percorre una curva costo-qualità.

Il guadagno dipende molto dal compito. Nella tabella degli autori il modello
forte è GPT-4 e quello debole Mixtral 8x7B, e per ciascun compito compare il
migliore dei loro router. Si fissa il punto in cui il router recupera metà del
divario di qualità fra i due, e si contano le chiamate al modello forte
necessarie per raggiungerlo, confrontandole con quelle di un instradamento
casuale. Su MT Bench il router richiede 3,66 volte meno chiamate, e la qualità
resta al 95% di quella del modello forte; su MMLU ne richiede 1,41 volte meno,
al 92%; su GSM8K 1,49 volte meno, all'87%.

Una **cascata**, invece, interroga i modelli in ordine e si ferma al primo la
cui risposta supera un criterio di accettazione $g(x, \hat{y}) \ge \tau_j$,
calcolato sulla risposta $\hat{y}$ da un valutatore addestrato. FrugalGPT
{cite}`chen2024frugalgpt` apprende congiuntamente l'ordine dei modelli e le
soglie, sotto un vincolo di budget. Se $u_j$ è la probabilità che la risposta di
$m_j$ venga accettata, dato che le precedenti non lo sono state, il costo atteso
è

$$
\mathbb{E}[C] = c_1 + (1 - u_1)\,c_2 + (1 - u_1)(1 - u_2)\,c_3 + \cdots,
$$

e la latenza si compone allo stesso modo: la cascata sostiene sempre il costo
$c_1$, e per ogni richiesta inoltrata somma il costo di tutte le chiamate
precedenti. [La cascata conviene quando $u_1$ è alto e il valutatore ha pochi
falsi positivi]{.pt-matita}, cioè accetta di rado risposte sbagliate: una
risposta sbagliata e accettata è infatti l'errore che la cascata non può
recuperare.

Con due modelli, e trascurando il costo del valutatore, la cascata costa meno
che inviare tutte le richieste al secondo modello se $c_1 + (1-u_1)c_2 < c_2$,
cioè se $u_1 > c_1/c_2$.

Il **fallback** risponde a un problema di disponibilità, e non di difficoltà. È
una lista ordinata di destinazioni in grado di svolgere lo stesso compito, che
si percorre quando la prima fallisce o supera il timeout; di solito ogni
destinazione sta dietro un circuit breaker, così che una destinazione con il
circuito aperto venga saltata senza attenderne la scadenza. Tre avvertenze
distinguono il fallback da un ritentativo qualsiasi.

La prima è che due modelli non sono intercambiabili: il tokenizzatore, la
lunghezza massima del contesto, il formato delle chiamate agli strumenti e il
comportamento sullo stesso prompt cambiano dall'uno all'altro, per cui il
ripiego va valutato con lo stesso protocollo del modello primario (la
valutazione descritta in {doc}`LLMOps </MLOps/llmops>`). La seconda è che il
ripiego scarica sulla riserva il traffico del primario nel momento stesso in cui
il primario cade, e una riserva dimensionata per il suo traffico normale cade a
sua volta: il guasto locale si propaga, come fra le centrali di AT&T. La
terza è che le destinazioni devono guastarsi in modo indipendente, senza
condividere la regione di calcolo, il fornitore o qualunque dipendenza comune
che le farebbe cadere insieme.

`````

## Vedere dove va il tempo

I meccanismi del gateway si possono governare solo se si osserva ciò che accade.
Le metriche aggregate di
{doc}`Sorvegliare un modello vivo </MLOps/monitoring-e-drift>` possono dire che
la p99 del TTFT è salita, ma non dicono in quale punto del percorso si è perso
il tempo. Per saperlo serve la **traccia distribuita** di ogni richiesta, cioè
il suo percorso cronometrato tratto per tratto.

`````{tab} Elementare

Un pacco spedito quattro giorni fa non è ancora arrivato. Il tempo medio di
consegna del corriere, due giorni, non dice niente su questo pacco in
particolare; il tracciamento sì. Ogni volta che il pacco passa da un luogo
qualcuno lo scansiona, e il sito del corriere mostra l'elenco delle scansioni
con l'ora: ritirato alle nove, al centro di smistamento alle undici, al
deposito della città alle sei di sera, e da lì nessuna scansione per tre
giorni. [Il ritardo ha un luogo preciso, il deposito]{.pt-matita}.

Con la risposta di un modello si fa lo stesso. Ogni tratto del percorso registra
quando comincia e quando finisce: il passaggio dal gateway, l'attesa imposta dal
limite di frequenza, la scelta del modello, la fila sulla replica, la lettura
del prompt, la scrittura della risposta. Alcuni tratti ne contengono altri, come
un deposito diviso in reparti: se per rispondere il modello va a cercare dei
documenti, quella ricerca è un tratto dentro un altro tratto. L'attesa della
prima parola, che nel cruscotto è un numero solo, nel tracciamento diventa la
somma delle attese che la compongono, e si vede quale di esse è cresciuta.

Ogni scansione porta anche un'etichetta. Nel caso di un modello l'etichetta
indica quale modello ha risposto, quanti token sono entrati e quanti sono
usciti, se gli appunti sull'inizio del prompt erano già pronti e, soprattutto,
se la richiesta era un secondo tentativo. Senza quest'ultima informazione, sul
cruscotto un'ondata di tentativi ripetuti sembra traffico vero.

Tracciare tutto rallenterebbe il servizio e riempirebbe i dischi, per cui si
traccia solo una parte dei pacchi. Chi decide quali pacchi seguire al momento
della partenza, prima di sapere come andrà la consegna, perde quasi sempre i
pochi pacchi in ritardo. Chi decide a consegna finita, invece, può conservare
sempre i pacchi lenti o finiti male, che sono quelli da cui si impara qualcosa;
deve però annotare le scansioni di tutti, e risparmia soltanto lo spazio sui
dischi. Il contenuto del pacco, infine, non si fotografa: il testo delle
domande e delle risposte può contenere i dati personali di chi scrive, e si
registra solo dove le regole lo consentono.

`````

`````{tab} Superiore

Una traccia è un albero di **span**. Ogni span ha un identificativo, il
riferimento allo span genitore, un istante d'inizio, uno di fine e un insieme di
attributi. Tutti gli span di una richiesta condividono l'identificativo di
traccia, che si propaga da un servizio all'altro insieme alla chiamata, ad
esempio in un'intestazione HTTP. Lo schema si è affermato con Dapper
{cite}`sigelman2010dapper`, e le due scelte che lo hanno reso sostenibile alla
scala di Google valgono ancora oggi: strumentare poche librerie comuni invece di
ogni singola applicazione, e campionare le tracce. Per una chiamata a un modello
generativo il cammino critico degli span scompone il TTFT in

$$
\text{TTFT} = t_{\text{gateway}} + t_{\text{limite}} + t_{\text{routing}} +
t_{\text{coda}} + t_{\text{prefill}} + t_{\text{rete}},
$$

più gli span figli che precedono il primo token, come i recuperi di documenti e
le chiamate a strumenti. Il termine $t_{\text{rete}}$ comprende i due tratti di
rete, l'andata della richiesta e il ritorno del primo token al cliente. È il
TTFT visto dal cliente, come in
{doc}`Misurare un servizio </MLOps/metriche-di-servizio>`; la somma
$t_{\text{coda}} + t_{\text{prefill}}$ è il tratto che la replica può misurare
in autonomia, cioè il TTFT lato server. Il TPOT, infine, è la durata dello span
di decode divisa per $N_{\text{out}} - 1$. [La p99 aggregata indica che uno dei
termini è cresciuto, mentre la traccia indica quale]{.pt-matita}.

Il campionamento in testa (*head-based*) si decide all'ingresso, con
probabilità fissa come in Dapper: è economico, ma perde quasi tutte le
richieste rare. Il campionamento in coda (*tail-based*), deciso a traccia
completa, trattiene tutte le richieste lente e tutte quelle in errore, con
l'onere di registrare ogni richiesta e di tenerne in memoria gli span finché la
richiesta non è conclusa.

Gli attributi propri di un LLM sono il modello e la sua versione,
$N_{\text{in}}$ e $N_{\text{out}}$, i token trovati nella cache del prefisso,
l'indice del tentativo e l'eventuale destinazione di ripiego. Senza gli ultimi
due attributi, una tempesta di ritentativi appare nelle metriche come un aumento
del traffico offerto, e la diagnosi prende la direzione sbagliata. Il testo dei
prompt e delle risposte può contenere dati personali, e si registra solo dove le
regole sulla loro protezione lo consentono, di solito in forma ridotta o
cifrata.

`````

## Provare a rompere

I meccanismi di difesa del gateway hanno un difetto in comune: entrano in
funzione solo quando qualcosa va storto, cioè di rado, e il codice che viene
eseguito di rado è il meno collaudato del sistema. Era il caso di AT&T, dove il
`break` sbagliato si trovava nel percorso di recupero. Il modo più affidabile
per sapere se un ripiego funziona è quindi farlo scattare apposta, in condizioni
controllate.

`````{tab} Elementare

Una scuola non aspetta un incendio per scoprire se l'uscita di sicurezza si
apre. Un paio di volte l'anno fa suonare l'allarme per finta, e tutti escono.
Prima di cominciare si stabilisce quando l'esercitazione si potrà dire riuscita
(tutti in cortile entro tre minuti, nessuno dimenticato in bagno), e a
esercitazione finita si confronta l'esito con quell'obiettivo. Se l'obiettivo è
stato raggiunto, la scuola ha una prova in più che il piano funziona; se non lo
è stato, ha scoperto il difetto in un giorno tranquillo invece che durante un
incendio.

[L'esercitazione si fa nella scuola vera, in orario di lezione, con i ragazzi
veri]{.pt-matita}: fatta di sabato a scuola vuota, direbbe che le porte si
aprono, e non che trecento persone le attraversano in tre minuti. Il guasto
simulato, invece, riguarda pochi: una sola classe trova chiusa la sua scala,
mentre tutte le altre escono come sempre. In questo modo la ressa nei
corridoi è quella reale e, se qualcosa va storto, il problema resta
circoscritto. È previsto anche un modo per interrompere tutto, se la prova
degenera.

Anche l'evento simulato cambia di volta in volta, perché gli incendi non
scelgono il momento comodo: un anno l'allarme suona mentre la scala principale è
chiusa per lavori, un altro durante la ricreazione. L'esercitazione, poi, si
ripete, perché la scuola cambia (un'aula nuova, un corridoio chiuso) e un piano
valido l'anno scorso può non esserlo più.

Con un servizio che risponde attraverso dei modelli si procede allo stesso modo.
Si spegne apposta una replica, si rallentano le risposte di un fornitore, si fa
rispondere a un modello «troppe richieste», e tutto questo riguarda solo una
piccola parte delle richieste vere, mentre le altre passano come sempre. Poi si
controlla se i ripieghi scattano, se il limite di frequenza protegge il servizio
e se i ritentativi restano entro il loro tetto. L'obiettivo con cui confrontare
l'esito è quello di sempre: la quota di richieste servite bene.

`````

`````{tab} Superiore

L’**ingegneria del caos** (*chaos engineering*) {cite}`basiri2016chaos` tratta
la resilienza come un'ipotesi da falsificare con esperimenti controllati, e
riassume il suo metodo in quattro principi, formulati a partire dall'esperienza
di Netflix. Il primo è definire uno *stato stazionario*, cioè un'uscita
misurabile del sistema che indica il funzionamento normale (a Netflix gli avvii
di streaming al secondo; per un servizio di modelli il goodput, o la conformità
agli SLO su TTFT e ITL), e ipotizzare che resti tale sia nel gruppo di
controllo sia in quello sperimentale. Il secondo è introdurre variabili che
riproducono eventi reali: la caduta di una replica, la latenza di una
dipendenza, risposte 429 o 5xx da un fornitore, la revoca di un'istanza
prerilasciabile, la perdita di una zona. [Il terzo è eseguire gli esperimenti
in produzione, perché solo lì il carico ha la sua distribuzione
vera]{.pt-matita}. Il quarto è automatizzarli perché vengano eseguiti con
continuità, dato che il sistema cambia e la fiducia acquisita ieri invecchia.
L'ipotesi è falsificata se lo stato stazionario differisce fra i due gruppi.

Per contenere il rischio, l'articolo limita l'esperimento a una piccola
percentuale degli utenti. La pratica successiva ne ha fatto un principio a sé,
il *raggio d'impatto* minimo (*blast radius*), accompagnato da un arresto
automatico legato allo stato stazionario.

Per un servizio che usa modelli, gli esperimenti più utili sono quelli sui
percorsi di recupero, perché il traffico normale li esercita di rado. Si
verifica che il circuit breaker si apra sopra la soglia, che il ripiego sostenga
il traffico del primario oltre a quello che già serve, che il budget dei
ritentativi regga quando il primario restituisce solo errori, e che la revoca di
un'istanza prerilasciabile non faccia perdere le richieste in corso. I guasti
metastabili spiegano perché serva la scala reale: la retroazione che li sostiene
dipende dall'intensità del carico, e una prova in piccolo può non innescarla
mai.

`````

Il gateway, dunque, lascia il modello com'è e gli costruisce intorno le
condizioni perché resti raggiungibile quando le cose vanno male. Limita chi
chiede troppo, ritenta senza moltiplicare il carico, instrada la richiesta al
modello meno costoso quando basta, ripiega su una riserva già collaudata e
registra quanto serve per capire che cosa è successo. Ciascuno di questi
meccanismi va collaudato provocando guasti di proposito, perché un `break` fuori
posto, come quello di AT&T, si nasconde nel codice che viene eseguito solo in
caso di guasto.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Il limite di frequenza funziona come il distributore del museo: stampa
  biglietti a ritmo fisso e ne tiene una pila, così in media si entra al ritmo
  della stampa e si possono fare raffiche grandi quanto la pila. Con i modelli i
  biglietti sono token: si prendono per la risposta più lunga permessa e si
  restituiscono quelli avanzati. Ogni cliente ha il suo distributore, perché chi
  esagera svuoti solo la propria pila, e un secondo tetto sulle persone presenti
  rallenta gli ingressi quando le sale si svuotano lentamente.
- Ripetere un messaggio funziona quando il primo si è perso per caso; quando non
  si viene richiamati perché chiamano tutti, i messaggi ripetuti moltiplicano il
  lavoro e la ressa continua anche dopo che la causa è passata. Ci si difende
  aspettando ogni volta di più, ciascuno con un'attesa un po’ casuale, mettendo
  un tetto ai messaggi ripetuti, rispondendo con un avviso che chiude subito, e
  saltando i messaggi scaduti invece di richiamare chi non aspetta più.
- Nella simulazione, dieci secondi di guasto con tre ritentativi lasciano il
  servizio a zero risposte utili ancora cinque minuti dopo; con un tetto del 10%
  ai ritentativi il servizio si riprende, anche se più lentamente che senza
  ritentativi, e scartando i tentativi scaduti si riprende più in fretta di
  tutti.
- Scegliere il modello prima di interrogarlo è il triage: costa poco e ogni
  tanto sbaglia. Provare prima il modello piccolo e passare al grande solo se
  serve è l'ambulatorio veloce che manda dallo specialista solo i casi che lo
  superano: decide meglio, ma chi ci passa paga due visite. Il ripiego su un
  altro modello è il trasferimento in un altro ospedale, che ha i suoi
  protocolli: va provato prima, deve reggere anche i pazienti del primo e non
  deve dipendere dallo stesso centralino.
- Per capire dove va il tempo di una risposta non bastano le medie del
  cruscotto: serve la sua traccia, cioè il percorso cronometrato tratto per
  tratto, come il tracciamento di un pacco; e ogni tratto indica se la richiesta
  era un secondo tentativo.
- I meccanismi che servono quando le cose vanno male si collaudano provocando
  guasti di proposito, come in un'esercitazione antincendio: nella scuola vera,
  facendo trovare il guasto a pochi mentre tutti gli altri escono come sempre, e
  confrontando il risultato con l'obiettivo fissato in partenza.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Il token bucket di capienza $b$ e ricarica $r$ ammette al più $b + r\,\Delta
  t$ di prelievi netti in ogni intervallo $\Delta t$. Per un LLM il costo è
  $N_{\text{in}} + N_{\text{out}}$: si preleva il maggiorante $N_{\text{in}} +
  N_{\text{max}}$ e si restituisce l'avanzo, e sul costo reale il limite si
  allarga degli avanzi delle prenotazioni aperte. I secchi per cliente e per
  modello, su richieste e su token, garantiscono l'isolamento; un limite
  $L_{\max}$ sulle richieste in volo ammette in media al massimo $L_{\max}/W$
  richieste al secondo, e si stringe quando il server rallenta.
- Con probabilità di fallimento $p$, uguale e indipendente per ogni tentativo,
  e $k$ ritentativi, i tentativi per richiesta sono $A = (1-p^{k+1})/(1-p)$,
  che tende a $k+1$ nel sovraccarico: la retroazione può rendere il guasto
  metastabile {cite}`bronson2021metastable`. Le difese sono il backoff
  esponenziale con jitter, il budget di ritentativi ($A \le 1{,}1$ in media con
  il 10%), il circuit breaker {cite}`nygard2007release` e la propagazione della
  scadenza. Il timeout di un modello generativo si fissa sul TTFT e sulla pausa
  fra token.
- Il router sceglie il modello prima di interrogarlo {cite}`ong2025routellm`;
  la cascata interroga i modelli in ordine e accetta una risposta in base al
  giudizio di un valutatore {cite}`chen2024frugalgpt`, con $\mathbb{E}[C] =
  c_1 + (1-u_1)c_2 + \cdots$. Il fallback risponde alla disponibilità: va
  valutato come il primario, dimensionato per il traffico che eredita e
  indipendente nei guasti.
- La traccia distribuita {cite}`sigelman2010dapper` scompone il TTFT nelle
  attese che lo compongono; per un LLM gli span riportano modello, versione,
  token, token trovati in cache e provenienza da ripiego o ritentativo.
- L'ingegneria del caos {cite}`basiri2016chaos` falsifica un'ipotesi sullo
  stato stazionario (goodput, conformità agli SLO) riproducendo in produzione
  guasti reali, su una piccola parte degli utenti e in modo continuo; è più
  utile sui percorsi di recupero, che il traffico normale esercita di rado.
```
`````

Il gateway decide a quale modello inviare una richiesta esaminando la richiesta
stessa. Quando a chiamare è un agente, però, le richieste appartengono a un
programma che si ferma ad aspettare il risultato di uno strumento e poi riparte;
le decisioni più importanti si spostano allora dentro la replica, e riguardano
la memoria della scheda grafica: le esamina la sezione
{doc}`Servire un agente </MLOps/servire-un-agente>`.

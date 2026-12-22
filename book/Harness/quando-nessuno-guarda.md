---
titolo_ricerca: "Osservabilità degli agenti ed entropia del codice"
descrizione: "Come dare agli agenti occhi sul proprio lavoro, seguire una
  richiesta da capo a fondo e contenere l'entropia che il codice generato
  accumula nel tempo."
---
# Quando nessuno guarda: osservabilità ed entropia

Nel progetto di OpenAI in cui il codice era scritto da un agente, per un certo
periodo la squadra ha dedicato ogni venerdì, un giorno su cinque della
settimana lavorativa, a ripulire il codice da ciò che Lopopolo chiama senza
mezzi termini «AI slop»: il lavoro approssimativo che un agente produce quando
nessuno lo corregge {cite}`lopopolo2026harness`.

La causa stava nel modo stesso in cui un agente lavora: imita gli schemi che
trova nel repository, compresi quelli storti, e così con il tempo il codice va
alla deriva. La pulizia del venerdì, però, non ha retto alla crescita del
progetto, e la squadra l'ha sostituita con regole scritte e con compiti di
pulizia che si avviano da soli, a cadenza regolare.

Lo stesso problema riguarda qualunque sistema che lavora quando nessuno lo
guarda, e si presenta sotto due aspetti. Il primo è l'osservazione: un agente
che lavora per ore, di notte, su un'applicazione reale deve poter vedere che
cosa fa l'applicazione, e chi lo sorveglia deve poter vedere che cosa ha fatto
l'agente. Il secondo è l'ordine del codice: anche quando ogni singola modifica
supera i controlli, la somma di migliaia di modifiche tende al disordine, e il
disordine viene a sua volta copiato.

## Dare occhi all'agente

A un certo punto la stessa squadra di OpenAI si è accorta che il collo di
bottiglia non era più la scrittura del codice ma il suo controllo, che
dipendeva dalla capacità delle persone di provare ciò che l'agente produceva.
La soluzione è stata permettere all'agente stesso di osservare l'applicazione.

In concreto, più agenti lavoravano in parallelo, ciascuno sulla propria copia
di lavoro del progetto (il *worktree* del
{doc}`loop engineering </IngegneriaLLM/loop-engineering>`). Da ogni copia si
poteva avviare un'istanza dell'applicazione, cioè un programma in esecuzione
riservato a quella copia, e l'agente la guidava da solo dentro un browser,
catturando le schermate delle pagine e leggendone la struttura.

Accanto a ogni istanza funzionava anche un sistema di osservazione tutto suo,
che raccoglieva i **log**, le righe di testo che il
programma scrive mentre lavora, e le **metriche** (*metrics*), i numeri che il
programma misura su sé stesso, come il tempo che impiega ad avviarsi o
il numero di richieste che serve al secondo. Raccoglieva inoltre le **tracce**
(*traces*), che ricostruiscono il percorso di ogni singola richiesta
attraverso i componenti del sistema e sono divise in intervalli (*span*), uno
per ciascun passaggio.

Per consultare log e metriche l'agente usava i rispettivi linguaggi di
interrogazione, come si fa con un database. Alla fine
di ogni compito tutto questo veniva smontato, così che il compito successivo
partisse da un ambiente pulito {cite}`lopopolo2026harness`.

Una volta che l'agente può osservare l'applicazione, [gli si possono affidare
richieste che prima non si potevano porre]{.pt-matita}. Due esempi sono
«l'avvio del servizio deve completarsi in meno di 800 millisecondi» e «nessun
intervallo dei quattro percorsi critici di un utente deve superare i due
secondi»; per un negozio, i percorsi critici sono operazioni come cercare un
prodotto o pagare. Sono requisiti che l'agente può verificare da solo,
interrogando le metriche e le tracce. La verifica autonoma serve perché nessuno
è lì a controllare: Lopopolo riferisce di singole esecuzioni dell'agente che
lavorano a un compito per più di sei ore, spesso mentre le persone dormono.

## Seguire una richiesta da capo a fondo

L'osservazione serve anche a un secondo scopo: capire che cosa succede dentro
il sistema che l'agente costruisce o mantiene, quando qualcosa si guasta in
silenzio. [I guasti peggiori di un sistema che risponde per mezzo di un modello
non sono gli errori, che fermano tutto e quindi si notano, ma le risposte
plausibili e sbagliate]{.pt-matita}.

Un esempio classico è un archivio di documenti interrogato per somiglianza,
come quello del {doc}`RAG </Transformers/rag>`. Al momento di costruire
l'archivio, mesi fa, un codificatore ha trasformato ciascun documento in un
vettore, una lista di numeri, e tutte le liste hanno la stessa lunghezza.
Quando arriva una domanda, un codificatore
trasforma in un vettore anche quella, e il sistema cerca i documenti i cui
vettori somigliano al suo, confrontandoli numero per numero. Il confronto,
però, ha senso soltanto fra liste della stessa lunghezza.

Supponiamo che un giorno il codificatore delle domande venga aggiornato a una
versione che produce liste di lunghezza diversa. Da quel momento nessuna
domanda trova più alcun documento. Se il codice di ricerca, per non bloccarsi
su un documento malformato, scarta senza segnalarlo ogni vettore che non si
può confrontare, il servizio non si interrompe: risponde cortesemente che non
ha trovato documenti pertinenti.

Un guasto del genere si scopre con un **giornale degli eventi**: una
registrazione che il programma stesso scrive a ogni fase del suo lavoro. Il
giornale non va confuso con il file di avanzamento del {doc}`passaggio di
consegne <passaggio-di-consegne>`, che è scritto dal modello.

Perché il giornale serva alla diagnosi devono valere due condizioni. La prima
è che gli eventi siano **strutturati**, cioè scritti con campi fissi e non come
frasi libere, così che un programma, o un agente, li possa filtrare e contare.
La seconda nasce dal fatto che nel giornale finiscono, mescolati, gli eventi di
tutte le richieste: ogni evento deve quindi portare l'identificativo della
richiesta a cui appartiene, e in questo modo si può seguire una singola
richiesta da capo a fondo attraverso le fasi.

Un programma riproduce il guasto in miniatura, con una domanda sui resi e un
archivio di mille documenti, e stampa prima la risposta che vede l'utente, poi
il giornale di quella richiesta.

```python
import itertools
import json

contatore = itertools.count(1)
eventi = []                                   # il giornale degli eventi

def registra(richiesta, fase, **campi):
    """Un evento per fase, sempre con l'identificativo della richiesta."""
    eventi.append({"richiesta": richiesta, "fase": fase, **campi})

# L'archivio dei documenti, codificati mesi fa in vettori da 8 numeri.
archivio = {f"doc{i}": [1.0] * 8 for i in range(1000)}

def codifica(testo):
    """Il codificatore, aggiornato ieri: ora produce vettori da 4."""
    return [0.5] * 4

def cerca(richiesta, domanda):
    q = codifica(domanda)
    registra(richiesta, "codifica", lunghezza=len(q))
    candidati, scartate = [], set()           # lunghezze dei vettori scartati
    for nome, v in archivio.items():
        if len(v) != len(q):                  # «prudente»: salta in silenzio
            scartate.add(len(v))
            continue
        candidati.append(nome)
    registra(richiesta, "recupero", visti=len(archivio),
             compatibili=len(candidati), scartate=sorted(scartate))
    return candidati

def rispondi(domanda):
    richiesta = f"r{next(contatore)}"         # lega fra loro gli eventi
    documenti = cerca(richiesta, domanda)
    registra(richiesta, "risposta", documenti=len(documenti))
    if not documenti:
        return "Non ho trovato documenti pertinenti."
    return f"Ecco {len(documenti)} documenti."

# Quello che vede chi usa il servizio: una risposta plausibile.
print(rispondi("Come si restituisce un prodotto difettoso?"))

# Quello che dice il giornale, seguendo la richiesta da capo a fondo.
traccia = [e for e in eventi if e["richiesta"] == "r1"]
for e in traccia:
    print(json.dumps(e, ensure_ascii=False))

dove = next(e for e in traccia if e.get("compatibili") == 0)
print(f"si azzera in «{dove['fase']}»: domanda da {traccia[0]['lunghezza']} "
      f"numeri, archivio da {dove['scartate'][0]}")
```

```text
Non ho trovato documenti pertinenti.
{"richiesta": "r1", "fase": "codifica", "lunghezza": 4}
{"richiesta": "r1", "fase": "recupero", "visti": 1000, "compatibili": 0, "scartate": [8]}
{"richiesta": "r1", "fase": "risposta", "documenti": 0}
si azzera in «recupero»: domanda da 4 numeri, archivio da 8
```

Chi legge soltanto la risposta non ha motivo di sospettare un guasto, perché è
possibile che nell'archivio non ci sia davvero niente sui resi. Chi invece
segue nel giornale la richiesta `r1` vede che sono stati esaminati mille
documenti e che nessuno era confrontabile con la domanda. Vede anche dove nasce
il problema: nella fase di recupero, in cui la domanda è un vettore di quattro
numeri mentre i documenti scartati sono vettori di otto.

La diagnosi è possibile grazie a due scelte, ed entrambe riguardano il codice
che sta intorno al modello. La prima è che il codice stesso scrive il
giornale, a ogni fase, che qualcuno se ne ricordi o no, e vi annota quanti
elementi entrano nella fase e quanti ne escono. In questo modo si trova il
punto in cui il conteggio si azzera, qualunque sia la causa, e il campo con le
lunghezze dei vettori scartati ne spiega anche il motivo. La seconda scelta è
che i campi seguono un formato fisso, che un agente può interrogare con la
stessa facilità di una persona.

Questo giornale, però, non vedrebbe il caso più insidioso: due codificatori
diversi che producono vettori della stessa lunghezza. In quel caso nessun
vettore viene scartato e i conteggi non si azzerano, ma la domanda viene
confrontata con documenti codificati in un altro modo. Per scoprire il guasto,
la versione del codificatore va salvata nell'archivio accanto a ciascun
vettore, e il giornale deve riportarla insieme a quella che ha codificato la
domanda.

`````{tab} Elementare

Nella bottega ogni ordine porta con sé un foglio di viaggio. Prendiamo un
ordine per una cassa con i suoi dodici ripiani. Ogni banco da cui l'ordine
passa aggiunge al foglio una riga, sempre con le stesse colonne: il banco,
quanti pezzi sono arrivati, quanti ne sono usciti e il motivo dei pezzi
mancanti. Al taglio: arrivati 12, usciti 12. Alla foratura: arrivati 12, usciti
12. All'incollaggio: arrivati 12, usciti 0, perché i ripiani non entravano
nelle casse.

Senza il foglio, il cliente riceve una cassa senza ripiani e un biglietto
cortese, «spiacenti, oggi niente ripiani», e sembra un caso. Con il foglio il
proprietario segue l'ordine da un banco all'altro e in un minuto
vede dove il conteggio si è azzerato: all'incollaggio. Lì scopre che qualcuno
ha cambiato le misure dei ripiani nuovi, mentre le casse, costruite mesi fa,
sono rimaste com'erano. Il banco, per non fermarsi su un pezzo difettoso, ha
messo da parte senza dire niente tutti i ripiani che non combaciavano.

A fine giornata i fogli non restano attaccati agli ordini: finiscono tutti,
mescolati, nello stesso raccoglitore, e a tenere insieme le righe di un ordine
è il numero d'ordine scritto all'inizio di ciascuna riga. Un banco che lavora
in due tempi, prima con la pressa e poi con il morsetto, scrive sotto la
propria riga due righe rientrate, una per passaggio. Il foglio diventa così un
piccolo albero, e se il conteggio si azzera dentro un banco si vede anche in
quale dei suoi passaggi.

A scrivere le righe non è l'artigiano, quando se ne ricorda: su ogni banco c'è
un contapezzi che conta da solo i pezzi che entrano e quelli che escono, e
stampa la riga. Così vengono annotate anche le cose che nessuno pensava di
dover annotare, ed è proprio da queste che si capisce un guasto che nessuno
aveva previsto.

Il contapezzi stampa a inchiostro, e nessuno può cancellare la riga di un altro
banco: così la sera si può ripercorrere il viaggio dell'ordine banco per banco,
com'è andato davvero. Il proprietario non è il solo a leggere il raccoglitore:
lo consulta anche l'artigiano del giorno dopo, prima di mettere mano a un
ordine che si è fermato.

Dare occhi agli artigiani vuol dire anche dar loro un banco di prova. Ognuno ne
ha uno tutto suo, dove monta il mobile appena fatto e lo usa come lo userebbe
il cliente, con un termometro nella pentola della colla e un orologio sulla
pressa. La sera il banco di prova si smonta, e il giorno dopo si riparte da uno
pulito. Così il requisito «la colla a sessanta gradi per dieci minuti» smette di
essere una sensazione e diventa una cosa che chiunque può controllare leggendo
due numeri. Poiché però un termometro oscilla, il requisito si controlla su
più letture, non su una sola.

`````

`````{tab} Superiore

Nei sistemi distribuiti una traccia è un albero di intervalli (*span*). Ogni
intervallo porta un identificativo di traccia, comune a tutto l'albero, un
identificativo proprio e quello dell'intervallo genitore; porta inoltre un
nome, un istante di inizio, un istante di fine e un insieme di attributi. Il
modello è quello di Dapper, il sistema di tracciamento di Google
{cite}`sigelman2010dapper`, reso poi uno standard da progetti aperti come
OpenTelemetry.

Il modello si applica direttamente a un agente: una sessione è una traccia, un
passo del ciclo è un intervallo, e una chiamata a uno strumento o al modello è
un intervallo figlio, con attributi come i token letti e scritti, l'esito e la
durata. La traccia di un agente ReAct, cioè la successione di pensieri, azioni
e osservazioni descritta nel {doc}`capitolo sugli agenti
</Agenti/agenti-e-tool-use>`, è il caso particolare di un albero con un solo
ramo. Nel giornale della richiesta `r1` l'identificativo è la traccia nella sua
forma minima, e le fasi sono gli intervalli, privi di tempi e di gerarchia.

Con questa rappresentazione la domanda «dove si è perso il segnale» diventa
un'interrogazione. Si cerca il primo intervallo in cui l'attributo che
interessa, qui il numero di candidati compatibili, si annulla, e lo si
confronta con il proprio ingresso e con l'intervallo che gli ha passato i dati.
È l'operazione che una persona farebbe a occhio, in una forma che un programma
può eseguire, e quindi anche un agente che diagnostica un fallimento a partire
dalle tracce, come richiede l'attribuzione dei fallimenti dell’{doc}`anatomia
dell'harness <overview>`.

Per il giornale dell'agente valgono due condizioni. La prima riguarda il punto
in cui il giornale viene scritto. L'harness si trova sull'unico canale fra il
modello e il mondo, la sequenza dei contesti montati, delle azioni e
delle osservazioni $(C_{k,t}, a_{k,t}, o_{k,t})$. Ne segue che un giornale
scritto dall'harness è completo per costruzione rispetto a ciò che l'agente ha
visto e fatto, mentre un giornale scritto dal modello contiene ciò che il
modello ha scelto di annotare. Questo giornale è inoltre indipendente
dal soggetto osservato, come il metro della {doc}`sezione sul collaudo
<finito-vuol-dire-collaudato>`. Per il codice dell'applicazione, come il
servizio dell'esempio, ci si avvicina alla stessa completezza facendo scrivere
il giornale al codice stesso, a ogni fase, e imponendo con un controllo statico
che gli eventi siano strutturati, come fa la squadra di Lopopolo.

La seconda condizione è che il giornale sia accodato e mai riscritto
(*append-only*): una sequenza di tuple $(k, t, C_{k,t}, a_{k,t}, o_{k,t})$ in
cui ogni passo aggiunge un elemento senza modificare i precedenti. Un giornale
così permette di ripercorrere a posteriori che cosa il modello ha visto a ogni
passo, purché registri il contesto effettivamente montato, cioè quello
successivo a un'eventuale compattazione. Non permette però di riprodurre
l'esecuzione (*replay*), perché $a \sim P_\theta$ è un campionamento, a meno di
riusare le uscite registrate del modello e di rieseguire soltanto il resto; e
anche allora gli strumenti possono rispondere in un altro modo.

Le metriche esposte all'agente trasformano un requisito di prestazione in un
predicato, con una cautela. Una latenza è una variabile aleatoria, per cui il
requisito «avvio in meno di 800 millisecondi» va posto su un quantile, stimato
su $n$ prove a carico noto, ad esempio $q_{0{,}95} < 0{,}8\ \text{s}$. Il
requisito «nessun intervallo oltre i due secondi» è posto su un massimo, la
statistica più sensibile al rumore. Lopopolo presenta
questi requisiti come richieste che l'agente può ora affrontare da solo, non
come condizioni che bloccano l'integrazione del codice, e dichiara di ridurre
al minimo i controlli bloccanti: spesso una prova instabile si rilancia,
invece di fermare tutto.

`````

## L'entropia, e la pulizia che non finisce

Il disordine che cresce da solo quando nessuno lo contrasta ha un nome preso
dalla fisica, **entropia**, e Lopopolo usa la parola in questo senso ampio. La
necessità di pulire, però, non riguarda soltanto il suo progetto, ma qualunque
codice scritto da un agente.

Un agente, infatti, impara dal contesto, e il suo contesto è il repository:
quando scrive codice nuovo imita gli schemi che trova intorno a sé, quelli
buoni e quelli cattivi. Una scorciatoia lasciata una volta diventa un esempio,
l'esempio diventa un'abitudine, e l'abitudine si moltiplica a ogni sessione.
Lopopolo chiama questo fenomeno **deriva** {cite}`lopopolo2026harness`.

La squadra di Lopopolo ha risposto in due modi. Il primo è scrivere nel
repository dei «principi d'oro», regole meccaniche e perentorie. Una chiede di
preferire le librerie di funzioni condivise a quelle che ogni agente si scrive
da sé, così che le condizioni che il codice deve rispettare ovunque siano
definite in un posto solo.
Un'altra chiede di non indovinare la forma dei dati, ma di controllarla nel
punto in cui entrano nel programma, oppure di usare librerie che dichiarano i
tipi, così che l'agente non possa costruire per errore su una forma solo
supposta.

Il secondo modo è la pulizia continua. A cadenza regolare alcuni compiti
eseguiti da agenti in sottofondo cercano gli scostamenti dai principi,
aggiornano un documento che assegna un voto di qualità a ogni parte del
prodotto e aprono richieste di modifica (*pull request*) piccole e mirate. Per
lo più queste richieste si rivedono in meno di un minuto e vengono integrate
automaticamente.

Lopopolo paragona il debito tecnico a un prestito a interesse alto: conviene
quasi sempre ripagarlo un poco alla volta, di continuo, invece di lasciarlo
crescere e affrontarlo a ondate dolorose. Con la pulizia continua gli schemi
storti si trovano e si correggono ogni giorno, anziché diffondersi per giorni o
settimane.

Per capire quali grandezze contano si può usare un modello semplice, a numeri
tondi. Il modello calcola, sessione dopo sessione, la frazione del codice che
segue uno schema storto, in due scenari: nel primo una scorciatoia viene
copiata in proporzione a quanto è diffusa, nel secondo viene copiata più
volentieri, per contagio.

A ogni passaggio la pulizia corregge una parte del codice storto, e la sua
efficacia si misura con la **permanenza**, cioè con il numero medio di sessioni
in cui uno schema storto resta nel codice prima di essere corretto. Il
programma stampa il disordine medio per quattro valori della permanenza; poi, a
permanenza dieci, confronta la pulizia continua con una pulizia a ondate, che
interviene ogni cinque sessioni; infine mostra che cosa succede senza pulizia.

```python
# Un modello a numeri tondi, non una misura: b è la frazione del codice che
# segue uno schema storto. A ogni sessione si riscrive una parte del codice,
# e il codice nuovo copia gli schemi che trova.
RISCRITTO = 0.2         # frazione del codice riscritta a ogni sessione
ERRORE = 0.1            # probabilità di sbagliare copiando uno schema sano
CONTAGIO = 0.4          # quanto più volentieri si copia una scorciatoia
ONDA = 5                # la pulizia a ondate passa ogni cinque sessioni
SESSIONI, REGIME = 600, 300          # le medie si prendono sulle ultime 300

def copia(b, contagio):
    """Probabilità di copiare uno schema storto, se lo è la frazione b."""
    return b + contagio * b * (1 - b)

def deriva(contagio, permanenza=None, a_ondate=False, sessioni=SESSIONI):
    """La frazione storta sessione per sessione. La pulizia corregge ogni
    volta una quota del codice storto, scelta perché uno schema storto resti
    in media `permanenza` sessioni prima di essere corretto."""
    if permanenza is None:
        quota = 0.0
    elif a_ondate:      # in media si aspetta (ONDA - 1) / 2 la prima ondata
        quota = ONDA / (permanenza + (ONDA - 1) / 2)
    else:
        quota = 1 / permanenza
    b, storia = 0.0, []
    for k in range(1, sessioni + 1):
        c = copia(b, contagio)
        nuovo = c + ERRORE * (1 - c)     # il codice riscritto è storto
        tolta = quota if (k % ONDA == 0 or not a_ondate) else 0.0
        b = (1 - RISCRITTO) * b + RISCRITTO * nuovo - tolta * b
        storia.append(b)
    return storia

def media(storia):
    return sum(storia[-REGIME:]) / REGIME

def it(x):                               # 0.167 -> 0,167
    return f"{x:.3f}".replace(".", ",")

print("permanenza   in proporzione   con contagio")
for p in (2, 5, 10, 20):
    print(f"{p:>2} sessioni {it(media(deriva(0, p))):>16} "
          f"{it(media(deriva(CONTAGIO, p))):>14}")
for contagio, nome in [(0, "in proporzione"), (CONTAGIO, "con contagio")]:
    onde = deriva(contagio, 10, a_ondate=True)[-REGIME:]
    print(f"a ondate, permanenza 10, {nome}: media {it(media(onde))}, "
          f"picco {it(max(onde))}")
print(f"senza pulizia, dopo {SESSIONI} sessioni: "
      f"{it(deriva(0)[-1])} e {it(deriva(CONTAGIO)[-1])}")
```

```text
permanenza   in proporzione   con contagio
 2 sessioni            0,038          0,044
 5 sessioni            0,091          0,127
10 sessioni            0,167          0,290
20 sessioni            0,286          0,541
a ondate, permanenza 10, in proporzione: media 0,167, picco 0,200
a ondate, permanenza 10, con contagio: media 0,289, picco 0,347
senza pulizia, dopo 600 sessioni: 1,000 e 1,000
```

Con la copia in proporzione il disordine cresce all'incirca come la permanenza:
quando la permanenza passa da cinque a dieci sessioni, il disordine sale da
0,091 a 0,167, quasi il doppio. Con il contagio cresce più in fretta che con la
copia in proporzione, e a permanenza venti raggiunge 0,541, più della metà del
codice, perché uno schema che resta più a lungo viene copiato più a lungo, e
più spesso di quanto sia diffuso.

A parità di permanenza la pulizia a ondate lascia in media quasi lo stesso
disordine della pulizia continua, ma lo fa oscillare a dente di sega, con
picchi più alti: con la copia in proporzione la media è 0,167 in tutti e due i
casi, ma le ondate arrivano a 0,200. Senza pulizia, in entrambi gli scenari,
alla fine tutto il codice è storto. La {numref}`fig-harness-deriva` mostra
l'andamento delle due pulizie sessione dopo sessione.

```{figure} ../figures/harness-deriva.svg
:name: fig-harness-deriva
:alt: "Due grafici, uno sopra l'altro, con le sessioni in orizzontale e la frazione di codice storto in verticale, da zero a 0,4. In ciascuno due curve con la stessa permanenza media di uno schema storto, 10 sessioni: la pulizia continua sale e si assesta su un valore, quella a ondate sale fra un passaggio e l'altro e ricade, a dente di sega. In alto, con la copia in proporzione, la media è 0,167 per la continua e 0,167 per le ondate, che toccano 0,200. In basso, con il contagio, tutto sale: media 0,290 e 0,289, picchi a 0,347."
:width: 95%

La frazione di codice storto sessione dopo sessione, con la stessa permanenza
media: la pulizia continua si assesta su un valore, quella a ondate sale fra
un passaggio e l'altro e ricade. Con il contagio tutto il disegno sale.
```

`````{tab} Elementare

Nella bottega gli artigiani si copiano a vicenda, senza farlo apposta: è il
modo più naturale di imparare il mestiere di quella bottega. Se un giorno
qualcuno fa un incastro in fretta, con due chiodi al posto della coda di
rondine, e lo lascia così, l'artigiano del giorno dopo lo vede e pensa che lì
si lavori in quel modo.

Se nessuno copiasse, i chiodi sarebbero soltanto quelli delle giornate storte,
pochi e sparsi. Ma gli artigiani si copiano: un incastro con i chiodi non
sparisce più, e ogni giornata storta ne aggiunge altri. In più i
chiodi si copiano anche più volentieri degli incastri fatti bene, perché
richiedono meno tempo: dopo un mese sono dappertutto.

Per un po’ il proprietario passa il venerdì a togliere chiodi e a rifare
incastri. La bottega però lavora ogni settimana di più, e un giorno solo non
basta più. Il proprietario allora cambia metodo e prende due provvedimenti.
Il primo è scrivere sul cartello due regole d'oro, «gli incastri si fanno con
le sagome della bottega, mai a occhio» e «si misura il legno prima di
tagliarlo, mai dopo»: così di chiodi ne nascono meno.

Il secondo provvedimento è assumere un artigiano notturno, che gira per la
bottega con le regole in mano. Non fa in tempo a rifare tutti gli incastri
sbagliati, ma ogni notte ne trova e ne rifà una parte, un piccolo
lavoro alla volta, e per ciascun lavoro lascia un biglietto. I lavori sono così
piccoli che vengono accolti senza aspettare il proprietario; lui, se vuole, la
mattina li guarda, un minuto ciascuno.

I chiodi non scendono mai a zero, perché ogni giorno qualcuno ne pianta di
nuovi: il loro numero si stabilizza quando i chiodi tolti ogni notte sono tanti
quanti quelli piantati di giorno. Se ne nasce uno al giorno e l'artigiano ogni
notte ne rifà uno su dieci, il numero si ferma intorno a dieci, perché un
chiodo resta lì in media dieci giorni. [Quanti chiodi ci sono dipende quindi
da quanti ne nascono e da quanto a lungo ciascuno resta prima di essere
rifatto]{.pt-matita}. E finché un chiodo resta, chi passa lo copia: per questo,
se ogni chiodo resta il doppio del tempo, i chiodi aumentano più di quanto
aumenterebbero se nessuno li copiasse, perché nel frattempo altri artigiani li
hanno imitati.

Una pulizia del venerdì che lasciasse ogni chiodo nella bottega per lo stesso
tempo medio darebbe all'incirca lo stesso disordine, ma concentrato alla
fine della settimana. Il giovedì la bottega è piena di chiodi, e chi arriva ne
trova di più da copiare; il venerdì il proprietario ha davanti cento incastri
rifatti tutti insieme, troppi per esaminarli con cura. Con l'artigiano
notturno, invece, il disordine resta basso ogni giorno, e ogni biglietto si
guarda in un minuto.

`````

`````{tab} Superiore

Il modello del programma è un modello a campo medio. Sia $b_k$ la frazione del
codice che segue uno schema storto dopo la sessione $k$. A ogni sessione viene
riscritta una frazione $\lambda$ del codice. Il codice nuovo copia uno schema
storto con probabilità $h(b_k)$ e, dove copia uno schema sano, sbaglia con
probabilità $\varepsilon$; la pulizia, infine, corregge la frazione $\gamma$
del codice storto. Ne segue la ricorrenza

$$
b_{k+1} = (1 - \lambda)\, b_k
+ \lambda \big[\, h(b_k) + \varepsilon\,\big(1 - h(b_k)\big) \big]
- \gamma\, b_k .
$$

Con la copia in proporzione, $h(b) = b$, la ricorrenza è lineare,
$b_{k+1} = b_k + \lambda\varepsilon(1 - b_k) - \gamma b_k$, e converge
geometricamente, con ragione $1 - \lambda\varepsilon - \gamma$, al punto fisso

$$
b^{*} = \frac{\lambda\,\varepsilon}{\lambda\,\varepsilon + \gamma},
$$

che con i valori del programma ($\lambda = 0{,}2$, $\varepsilon = 0{,}1$,
$\gamma = 0{,}1$) vale $0{,}02/0{,}12 \approx 0{,}167$. L'effetto
dell'imitazione si vede per differenza. Senza imitazione il codice riscritto
devierebbe soltanto con probabilità $\varepsilon$, e la frazione si fermerebbe
a $\lambda\varepsilon/(\lambda + \gamma)$, che in assenza di pulizia vale
$\varepsilon$. Con l'imitazione e senza pulizia la frazione tende a uno, perché
lo schema copiato non si diluisce e ogni sessione ne aggiunge altro.

Si noti però che la copia in proporzione non moltiplica le deviazioni: con
$\varepsilon = 0$ e senza pulizia un seme di deviazione resta com'è. Perché
l'abitudine «si moltiplichi» serve una copia che amplifica, come $h(b) = b +
\kappa\, b(1 - b)$ con $\kappa > 0$, in cui la scorciatoia viene copiata più
spesso di quanto sia frequente. In questo caso, con $\varepsilon = 0$ e
linearizzando in $b = 0$, si ottiene $b_{k+1} \approx (1 + \lambda\kappa -
\gamma)\, b_k$, e il seme invade il codice se $\lambda\kappa > \gamma$.

Per confrontare le due pulizie si usa la legge di Little: a regime la frazione
media è il prodotto del tasso $A$ con cui nascono le deviazioni per la loro
permanenza media $\bar{W}$,

$$
\bar{b} = A(\bar{b})\, \bar{W}.
$$

La pulizia continua dà $\bar{W} = 1/\gamma$, e ponendo
$A = \lambda\varepsilon(1 - b)$ la legge ritrova $b^{*}$. Una pulizia a ondate
che ogni $P$ sessioni corregge la frazione $\Gamma$ dà
$\bar{W} \approx P/\Gamma - P/2$, perché ogni deviazione aspetta in media
mezzo periodo l'arrivo della prima ondata. Nel programma, che corregge alla
fine del periodo, si ha $P/\Gamma - (P - 1)/2$.

Con la copia in proporzione, finché $b$ è piccolo, il tasso $A$ quasi non
dipende da quanto a lungo restano le deviazioni, e $\bar{b}$ cresce come
$\bar{W}$. Con il contagio $A$ cresce con $b$, perché ogni sessione di
permanenza è anche una sessione in cui la deviazione viene copiata, ma solo
finché resta abbastanza codice sano da contagiare. Ne segue che, finché $b$ è
piccolo, $\bar{b}$ cresce più in fretta di $\bar{W}$, e che per $\bar{W} >
1/(\lambda\kappa)$ il disordine invade il codice anche senza errori nuovi. A
parità di $\bar{W}$ le due pulizie danno quasi la stessa media, esattamente la
stessa nel caso lineare, ma le ondate producono un dente di sega, con picchi
sopra la media.

Questa è la forma dell'interesse composto (*compound*) con cui Lopopolo
descrive il debito tecnico: [a contare è la permanenza]{.pt-matita}. Una
squadra di capacità fissa allunga la permanenza man mano che il codice cresce,
ed è così che falliva la pulizia del venerdì. I principi scritti abbassano
$\varepsilon$, e anche $\kappa$ se rendono la scorciatoia meno facile da
copiare; la pulizia in sottofondo accorcia $\bar{W}$. Si tratta però di un
modello, con parametri non misurati, che assume codice riscritto a caso, una
copia che attinge da tutto il repository, dimensioni e parametri costanti e
correzioni perfette.

`````

Anche l'harness, con il tempo, si appesantisce: ogni componente aggiunto per
riparare un guasto resta al suo posto anche quando il guasto non c'è più.
L’{doc}`anatomia dell'harness <overview>` ha già descritto come lo si
alleggerisce: si toglie un componente e si osserva che cosa succede
(un'ablazione), a ogni cambio di modello e con le cautele del caso.

Rajasekaran è arrivato a questo metodo per tentativi, quando è uscito un
modello più recente, lavorando sul suo harness a tre agenti: uno pianifica il
progetto, uno lo costruisce e uno lo valuta. Il primo intervento, una
semplificazione drastica fatta tutta in una volta, non raggiungeva più i
risultati dell'harness originale e non permetteva di capire quali componenti
fossero davvero indispensabili. Rajasekaran ha quindi tolto
un componente alla volta, osservando per ciascuno l'esito di una sola
costruzione, senza ripetizioni. Ha eliminato la divisione del lavoro in tappe;
ha tenuto il pianificatore, senza il quale il costruttore realizzava un
prodotto più povero di quello richiesto; e ha ridotto il valutatore a un solo
controllo finale {cite}`rajasekaran2026harness`.

Un harness da cui nessuno toglie i componenti superati diventa un altro
deposito di regole scadute, come il manuale unico che la {doc}`sezione sul
repository come memoria <il-repository-come-memoria>` sconsiglia.

Le tracce, infine, permettono di calcolare quanto un compito è costato e
quanto è durato: basta sommare ciò che registrano i loro intervalli, cioè i
token letti e scritti e i tempi di attesa degli strumenti. Da qui parte il
{doc}`conto di un compito <il-conto>`.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un agente che lavora da solo per ore deve poter vedere che cosa fa
  l'applicazione: le righe che scrive, i numeri che misura su di sé, il
  percorso di ogni richiesta. Così un requisito come «partire in meno di otto
  decimi di secondo» diventa una cosa che si controlla, su più letture.
- I guasti peggiori non si notano: una parte del sistema cambia e un'altra no,
  un pezzo viene scartato senza avvisare, e il sistema risponde in modo
  cortese ma sbagliato. Li trova chi segue una richiesta da capo a fondo, con
  un foglio di viaggio in cui ogni banco scrive sempre nelle stesse colonne.
- A riempire il foglio è il contapezzi di ogni banco, non l'artigiano quando
  se ne ricorda, e lo riempie a inchiostro: così si possono ripercorrere anche
  i guasti che nessuno aveva previsto.
- Gli agenti copiano ciò che trovano, compresi gli errori, e una scorciatoia
  viene copiata più volentieri. Le regole d'oro scritte fanno nascere meno
  scorciatoie, e la pulizia di ogni notte toglie una parte di quelle già nate.
- Il disordine dipende da quanto ne nasce e da quanto a lungo resta: pulendo
  un poco ogni giorno, ogni chiodo resta poco tempo e viene quindi copiato
  meno.
- Anche l'harness accumula precauzioni: quelle che non servono più vanno
  tolte una alla volta, osservando che cosa succede.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Esporre all'agente log, metriche e tracce di un'istanza per ogni copia di
  lavoro gli permette di verificare da solo i requisiti di prestazione, che
  vanno posti su quantili {cite}`lopopolo2026harness`.
- Una traccia è un albero di intervalli con identificativi comuni
  {cite}`sigelman2010dapper`; con eventi strutturati e un identificativo di
  correlazione, la domanda «dove si è perso il segnale» diventa
  un'interrogazione.
- Il giornale dell'agente sta sul canale $(C_{k,t}, a_{k,t}, o_{k,t})$: se lo
  scrive l'harness è completo per costruzione, se è accodato si può
  ripercorrere, e si può riprodurre soltanto se registra anche le uscite del
  modello, e se gli strumenti rispondono come allora.
- Deriva: $b_{k+1} = (1 - \lambda) b_k + \lambda[h(b_k) + \varepsilon(1 -
  h(b_k))] - \gamma b_k$. Con copia proporzionale $b^{*} = \lambda\varepsilon /
  (\lambda\varepsilon + \gamma)$ e $b \to 1$ senza pulizia; con il contagio il
  seme invade il codice se $\lambda\kappa > \gamma$.
- Legge di Little, $\bar{b} = A(\bar{b})\,\bar{W}$: conta la permanenza, e con
  il contagio il disordine, finché è piccolo, cresce più in fretta della
  permanenza; a parità di permanenza le ondate danno quasi la stessa media
  della pulizia continua, con picchi più alti.
- L'harness si alleggerisce togliendo un componente alla volta e osservando
  l'esito, a ogni cambio di modello {cite}`rajasekaran2026harness`.
```

`````

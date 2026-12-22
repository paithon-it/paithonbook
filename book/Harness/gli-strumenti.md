---
titolo_ricerca: "Strumenti degli agenti: shell, codice e contesto"
descrizione: "Come si progettano gli strumenti di un agente: ogni strumento è un
  pezzo di contesto, conta che cosa torna indietro, e la shell allarga il raggio
  d'azione."
---
# Gli strumenti: l'interfaccia fra l'agente e il computer

Un gruppo di ricercatori di Princeton ha dato a un modello di linguaggio
l'accesso alla riga di comando di un computer, la **shell**, e gli ha chiesto di
correggere segnalazioni di errore reali, tratte dal banco di prova SWE-bench
già presentato nella {doc}`sezione sulla valutazione degli agenti
</Agenti/architetture-e-valutazione>`. Il modello sapeva scrivere codice, ma
usava male il computer. Per orientarsi nel progetto apriva le cartelle ed
elencava i file uno alla volta; le ricerche con `grep`, il comando che cerca una
parola nei file, a volte gli restituivano pagine intere di righe non
pertinenti; per modificare un file doveva riscriverlo da capo, oppure
sostituire il testo riga per riga, e se la modifica introduceva un errore nel
codice nessuno glielo segnalava.

Da queste difficoltà John Yang, Carlos E. Jimenez e i loro colleghi hanno
ricavato l'idea che dà il titolo al loro lavoro: un modello che usa un
computer è un utente di tipo nuovo, e [lavora meglio con un'interfaccia
pensata per lui che con una pensata per le persone]{.pt-matita}. L'hanno
chiamata **interfaccia agente-computer** (*agent-computer interface*, ACI), e
comprende i comandi che il modello può dare, il modo in cui questi comandi gli
vengono descritti, la forma in cui il computer gli risponde e la parte delle
risposte passate che resta nel suo contesto {cite}`yang2024sweagent`.

Il loro agente, SWE-agent, aggiunge alla shell pochi comandi: un visualizzatore
che mostra un file cento righe alla volta, con i numeri di riga e l'indicazione
di quante righe restano sopra e sotto; una ricerca che restituisce al più
cinquanta risultati e, se ce ne sono di più, invita il modello a restringere la
ricerca; un comando di modifica che sostituisce un intervallo di righe e viene
rifiutato se il linter (il programma che segnala le violazioni di una regola,
già incontrato nel {doc}`collaudo <finito-vuol-dire-collaudato>`) trova un
errore nel risultato. Quando un comando non stampa niente, il modello riceve
una frase che lo dice, e delle risposte passate restano nel contesto per intero
soltanto le ultime cinque.

Gli autori hanno confrontato diverse configurazioni a parità di modello (GPT-4
Turbo) e sulle stesse trecento segnalazioni, un sottoinsieme chiamato SWE-bench
Lite. SWE-agent ne risolveva il 18,0%, un agente che disponeva della sola shell
l’11,0%. Quando a SWE-agent si toglieva soltanto il comando di modifica, la
quota scendeva al 10,3%, quasi la stessa della sola shell (31 segnalazioni
risolte contro 33).

Questi numeri vanno letti con cautela, perché ogni configurazione ridotta è
stata provata una volta sola, mentre quella completa, provata sei volte, ha
dato risultati compresi fra il 17,33% e il 18,67%: una differenza di un punto o
poco più può quindi dipendere dal caso. È la stessa cautela che
l’{doc}`anatomia dell'harness <overview>` raccomanda a chi toglie un componente
alla volta per misurarne il peso.

In tutte le prove il modello era lo stesso, con gli stessi pesi, cioè gli
stessi numeri appresi durante l'addestramento. Cambiavano i comandi, le loro
descrizioni, le risposte e la parte delle risposte che restava nel contesto:
quasi tutto il sottosistema che l'anatomia chiama strumenti, più una parte del
lavoro con cui il ciclo monta il contesto. Gli strumenti sono le operazioni che
il modello può chiedere di eseguire al programma che lo ospita, insieme alle
regole che stabiliscono quali di queste operazioni il programma esegue senza
chiedere un'approvazione.

Il {doc}`ciclo dell'agente </Agenti/agenti-e-tool-use>` ha mostrato come
funziona una singola chiamata: il modello scrive il nome dello strumento e gli
argomenti, e il programma esegue l'operazione e restituisce il risultato. Chi
progetta un harness deve rispondere ad altre domande: quali strumenti dare al
modello, che cosa devono restituire, in che modo devono modificare il codice e
fin dove devono poter arrivare i loro effetti.

## Uno strumento è un pezzo di contesto

Le definizioni degli strumenti, cioè il nome, la descrizione e l'elenco degli
argomenti che ciascuno accetta, entrano nel contesto a ogni passo, che lo
strumento serva o no. Anche ciò che uno strumento restituisce entra nel
contesto, e ci rimane: il modello lo rilegge a ogni passo successivo. Per
questo [progettare gli strumenti vuol dire progettare il contesto]{.pt-matita}.

Ken Aizawa, che ha raccolto le indicazioni di Anthropic sugli strumenti per
agenti, parte da un errore che giudica frequente: trasformare in strumenti, una
per una, le funzioni che un servizio mette a disposizione degli altri programmi
{cite}`anthropic2025tools`. Ad esempio, un programma può scorrere una rubrica
di mille contatti uno alla volta, perché la sua memoria è una risorsa
abbondante. Un agente, invece, deve leggere per intero la rubrica che lo
strumento `elenca_contatti` gli restituisce, e riempie il contesto di nomi che
non gli servono. Lo strumento adatto all'agente è `cerca_contatti`, che
restituisce soltanto i contatti cercati.

Da qui discendono alcuni principi. Gli strumenti devono essere pochi, perché
ogni definizione in più è testo da rileggere a ogni passo e un'occasione in più
di scegliere lo strumento sbagliato. Fra i guasti che il {doc}`context
engineering </IngegneriaLLM/context-engineering>` descrive c'è il caso di un
modello piccolo che, con quarantasei strumenti in elenco, non riusciva a
soddisfare la richiesta, e con diciannove la portava a termine
{cite}`breunig2025contexts`. Ciascuno strumento deve avere uno scopo chiaro e
distinto da quello degli altri, perché due strumenti che si sovrappongono
lasciano l'agente incerto su quale usare. Gli strumenti vanno anche costruiti
su misura per il compito: un `cerca_log` che di un log (il registro delle righe
che un programma scrive mentre lavora) restituisce soltanto le righe pertinenti
è migliore di un `leggi_log` che lo restituisce per intero
{cite}`anthropic2025tools`.

Uno strumento specifico come `cerca_ordini(cliente)` dichiara da sé a che cosa
serve, mentre uno generico come `esegui_sql(query)`, che esegue qualunque
interrogazione al database, lascia all'agente il compito di scrivere
l'interrogazione giusta, e insieme la libertà di scriverla sbagliata. Infine, i
nomi e le descrizioni degli strumenti sono a tutti gli effetti un prompt: la
descrizione va scritta come la si scriverebbe per un collega appena arrivato, e
i nomi degli argomenti non devono lasciare ambiguità. Si scrive quindi
`id_utente`, e non `utente`, che potrebbe essere un nome, un indirizzo o un
numero.

## Che cosa torna indietro

L'altra metà del contesto occupato da uno strumento è la sua uscita, cioè ciò
che restituisce. Un comando eseguito così com'è restituisce tutto quello che
stampa: un log può essere lungo quattromila righe, e in quel caso entra per
intero nel contesto. Lo stesso comando, troncato alle prime cento righe, occupa
poco spazio ma tace su tutto il resto: se l'errore si trova più in basso, il
modello legge cento righe in cui non c'è niente di anomalo e ne conclude che
tutto funziona. Aizawa raccomanda di troncare, suddividere in pagine o filtrare
le risposte lunghe e, quando si tronca, di dire all'agente come ottenere il
resto {cite}`anthropic2025tools`. Troncare vuol dire anche scegliere che cosa
tenere, e gli errori vanno messi per primi.

Un'uscita, inoltre, può avere lo stesso aspetto in due situazioni diverse, e il
caso tipico è l'uscita vuota. Quando termina, `grep` restituisce un numero che
descrive l'esito, il codice d'uscita: 1 se non ha trovato niente, 2 se qualcosa
è andato storto, come quando un file non esiste, e in quel caso scrive
anche un messaggio d'errore, su un canale separato. Uno strumento che passa al
modello soltanto l'uscita normale riduce quindi i due casi alla stessa risposta
vuota, e [l'agente legge «niente da trovare» dove c'era un guasto]{.pt-matita}.
Per questo SWE-agent avverte il modello quando un comando è riuscito senza
stampare niente. Per la stessa ragione MCP, il protocollo con cui
un'applicazione comunica con i suoi strumenti, chiede che l'errore di uno
strumento torni al modello dentro la risposta, contrassegnato come errore:
se fosse segnalato in un altro modo, il modello non lo vedrebbe
{cite}`mcp2025specification`.

La stessa ambiguità riguarda i singoli valori. Un'ora scritta senza il fuso
orario può spostare di ore un lavoro programmato, e l'ambiguità scompare se
l'uscita dichiara il tipo di ogni valore, con il fuso orario o l'unità di
misura. Allo stesso modo, un messaggio d'errore che dice soltanto «argomento non
valido» costringe il modello a indovinare, mentre un messaggio che nomina il
valore sbagliato, quello atteso e un esempio di chiamata corretta gli dice che
cosa fare, come i messaggi che insegnano descritti nel collaudo.

Resta il problema delle ripetizioni. Un ciclo ritenta le chiamate: se
l'esito di una chiamata non arriva, per un tempo di attesa scaduto o una
connessione caduta, la chiamata viene inviata di nuovo, e lo strumento non sa
se si tratta di una richiesta nuova o della stessa richiesta ripetuta.

Uno strumento si dice **idempotente** se, eseguito due volte con gli stessi
argomenti, lascia le cose come le lascerebbe eseguito una volta, e uno
strumento così si può ritentare senza precauzioni. Uno strumento che aggiunge,
sottrae o spedisce ha bisogno di un modo per riconoscere la ripetizione: la
{doc}`sezione sul grafo <dal-ciclo-al-grafo>` tornerà su questo punto con le
chiavi d'idempotenza, a proposito della ripresa dopo un guasto.

Un programma confronta tre uscite possibili per un log di quattromila righe che
contiene un solo errore, alla riga 2.731; i numeri sono scelti per l'esempio,
non misurati. Le tre uscite sono il log intero, le sue prime cento righe e
un'uscita progettata, che contiene al più cento righe in tutto: in cima gli
errori, poi le prime e le ultime righe del log, e una riga che spiega come
chiedere il resto. Il log arriva al passo dieci di una sessione di sessanta
passi, e resta nel contesto fino alla fine.

```python
import textwrap

# Un log di 4.000 righe con un solo errore, alla riga 2.731: a numeri tondi,
# non una misura.
log = [f"{i:04d} INFO richiesta servita" for i in range(1, 4001)]
log[2730] = "2731 ERROR connessione al database rifiutata"
TETTO = 100                            # righe che lo strumento restituisce

def it(n):                             # 200000 -> 200.000
    return f"{n:,}".replace(",", ".")

def prime_righe(righe):
    """Il comando lanciato così com'è, tagliato al tetto."""
    return righe[:TETTO]

def progettato(righe):
    """Al più TETTO righe in tutto: prima gli errori, con un tetto anche
    loro, poi testa e coda del log, e una riga su come chiedere il resto."""
    if len(righe) <= TETTO:                       # un log corto passa intero
        return list(righe)
    errori = [i for i, r in enumerate(righe) if " ERROR " in r]
    cima = errori[:TETTO // 2]
    posto = TETTO - len(cima) - 1
    testa = [i for i in range(posto // 2) if i not in cima]
    coda = [i for i in range(len(righe) - (posto - posto // 2), len(righe))
            if i not in cima]
    nota = (f"[omesse {it(len(righe) - len(cima + testa + coda))} righe; "
            f"errori: {it(len(errori))}, in cima: {len(cima)}; per una "
            f"fetta: fetta_log(da, a); per cercare: cerca_log(testo)]")
    return ([righe[i] for i in cima + testa] + [nota]
            + [righe[i] for i in coda])

PASSI, ARRIVO = 60, 10                 # il log arriva al passo 10 di 60
for nome, uscita in [("tutto il log", log),
                     ("prime cento righe", prime_righe(log)),
                     ("progettato", progettato(log))]:
    visto = "sì" if any(" ERROR " in r for r in uscita) else "no"
    riletture = len(uscita) * (PASSI - ARRIVO)    # dal passo 11 al 60
    print(f"{nome:>17}: {it(len(uscita)):>5} righe, errore in vista: "
          f"{visto}, righe rilette: {it(riletture)}")
uscita = progettato(log)
print(uscita[0])
print(textwrap.fill(next(r for r in uscita if r.startswith("[omesse")),
                    76, subsequent_indent=" "))
pieno = [r.replace("INFO", "ERROR") for r in log]   # e se fosse tutto errori?
print(f"con {it(len(pieno))} errori: {len(progettato(pieno))} righe")
```

```text
     tutto il log: 4.000 righe, errore in vista: sì, righe rilette: 200.000
prime cento righe:   100 righe, errore in vista: no, righe rilette: 5.000
       progettato:   100 righe, errore in vista: sì, righe rilette: 5.000
2731 ERROR connessione al database rifiutata
[omesse 3.901 righe; errori: 1, in cima: 1; per una fetta: fetta_log(da, a);
 per cercare: cerca_log(testo)]
con 4.000 errori: 76 righe
```

Il log intero mostra l'errore, ma il modello deve rileggerlo a ogni passo
successivo: quattromila righe per cinquanta passi, cioè duecentomila righe
rilette in tutto. Le altre due uscite ne fanno rileggere cinquemila ciascuna. Il
costo è lo stesso, ma le due uscite sono molto diverse: nelle prime cento righe
l'errore non compare, mentre nell'uscita progettata è la prima riga, e la nota
dice quante righe del log mancano e come chiederle. Anche gli errori hanno un
tetto, di cinquanta righe: se il log contiene soltanto errori, l'uscita contiene
cinquanta errori, la nota e le ultime venticinque righe del log, 76 righe in
tutto.

`````{tab} Elementare

L'artigiano, cioè il modello, lavora al banco e dal banco non si allontana mai.
In questa bottega gli attrezzi non sono appesi alla parete, ma stanno in
magazzino, dietro uno sportello, e a usarli per lui è il magazziniere, che nella
realtà è il programma che esegue le richieste del modello. L'artigiano scrive su
un biglietto che cosa gli serve (il biglietto è la chiamata a uno strumento); il
capobottega, cioè il ciclo, porta il biglietto allo sportello e torna con la
risposta del magazziniere (l'uscita dello strumento). La risposta viene
appoggiata sul tavolo, che è il contesto, e lì rimane. L'artigiano infatti non
ricorda niente da una mossa all'altra, e a ogni mossa rilegge tutto quello che
c'è sul tavolo.

Sul tavolo c'è anche l'elenco degli attrezzi, con una voce per ciascuno: il
nome, a che cosa serve e che cosa scrivere sul biglietto per chiederlo.
L'artigiano rilegge l'elenco a ogni mossa, comprese le voci che quel giorno non
gli servono, e quindi un elenco di quaranta voci gli fa perdere ogni volta più
tempo di uno di dodici. Se poi due voci si somigliano, come «cerca un pezzo» e
«trova in magazzino», l'artigiano a volte sceglie quella sbagliata, e riceve una
risposta che non gli serviva.

Una mattina l'artigiano chiede le viti da quattro millimetri. Un magazziniere
sbrigativo gliene rovescia sul tavolo quattromila, e da quel momento l'artigiano
deve riguardare tutte quelle viti a ogni mossa. Un altro magazziniere gliene
porta venti e nient'altro, e l'artigiano crede che siano tutte quelle che ci
sono. Il magazziniere bravo ne porta venti, con una nota in cima: «Attenzione,
una scatola ha le viti difettose. Ce ne sono altre 3.980 in tre cassetti:
chiedimi il cassetto, o dimmi la lunghezza che ti serve.»

Una risposta arrivata alle nove del mattino, poi, si rilegge fino a sera. Per
questo il capobottega lascia ogni risposta sul tavolo soltanto per le cinque
mosse successive al suo arrivo; poi la toglie, e al suo posto lascia una riga:
«qui c'era l'elenco delle viti».

Un giorno l'artigiano chiede le cerniere piccole, e la risposta è «niente». Il
cassetto era vuoto, oppure era chiuso a chiave e il magazziniere non l'ha
aperto? La risposta è la stessa nei due casi, e quindi l'artigiano si comporterà
allo stesso modo: ordinerà cerniere nuove, anche se, nel caso del cassetto
chiuso, le cerniere c'erano già. Il magazziniere bravo scrive «cassetto
vuoto» oppure «cassetto chiuso, la chiave ce l'ha il proprietario». Allo stesso
modo scrive «listelli da 40 centimetri», e non «da 40»; e a una richiesta
sbagliata risponde «le viti da quattro esistono lunghe 20, 30 o 50 millimetri:
scegline una».

A volte, infine, una risposta si perde, e il capobottega riporta allo sportello
lo stesso biglietto. Per il magazziniere due biglietti uguali sono due
richieste distinte. Se il biglietto dice «Aggiungi venti viti alla cassa
dell'ordine dodici», il magazziniere lo esegue due volte e nella cassa
finiscono quaranta viti. Se invece dice «la cassa dell'ordine dodici deve avere
venti viti», la seconda volta il magazziniere trova il lavoro già fatto e non
tocca niente, come succede con le richieste che si limitano a leggere. Ma se
fra i due biglietti un altro artigiano ha aggiunto cinque viti per un motivo
suo, il biglietto ripetuto gliele toglie. Resta il caso di «spedisci la cassa»,
che non si può trasformare in un «deve avere» e per questo porta un numero: se
il magazziniere vede due volte lo stesso numero, risponde «già fatto».

`````

`````{tab} Superiore

Riprendiamo la notazione dell’{doc}`anatomia dell'harness <overview>`: l'azione
$a_{k,t}$ produce l'osservazione $o_{k,t}$, che entra nel contesto $C_{k,t+1}$ e
in tutti i contesti successivi della sessione. Sia $\mathrm{tok}(\cdot)$ il
numero di token di un testo, e in particolare $\mathrm{tok}(\mathcal{T})$ il
numero di token delle definizioni del catalogo. Su $T$ passi, finché
$\mathrm{monta}$ accoda tutto senza comprimere, il numero totale di token letti
è

$$
\begin{aligned}
L = \sum_{t=1}^{T} \mathrm{tok}(C_{k,t})
&= T\,\big[\mathrm{tok}(I) + \mathrm{tok}(\mathcal{T})
  + \mathrm{tok}(M_k) + \mathrm{tok}(x)\big] \\
&\quad + \sum_{i=1}^{T-1} (T - i)\,
  \big[\mathrm{tok}(a_{k,i}) + \mathrm{tok}(o_{k,i})\big],
\end{aligned}
$$

dove $I$ sono le istruzioni, $M_k$ lo stato caricato e $x$ il compito. È il
calcolo del {doc}`passaggio di consegne <passaggio-di-consegne>`, con i singoli
termini scritti per esteso. Il catalogo costa $\mathrm{tok}(\mathcal{T})$ token
a ogni passo, che gli strumenti vengano usati o no. La cache del prefisso ne
riduce il costo, ma non libera spazio nella finestra e non elimina la
confusione che Drew Breunig osserva al crescere del numero $|\mathcal{T}|$
degli strumenti {cite}`breunig2025contexts`. Un'osservazione costa la sua
lunghezza moltiplicata per il numero di passi che restano, $(T -
i)\,\mathrm{tok}(o_{k,i})$, e quindi costa di più quando arriva presto.

Questo costo si può ridurre in due modi. Un'uscita limitata in tutto a
$\mathrm{tok}_{\max}$ token, che riporta il numero degli elementi omessi e un
cursore per la pagina successiva, costa al più $(T - i)\,\mathrm{tok}_{\max}$;
se conserva soltanto una parte degli elementi, li sceglie in ordine di
informazione, prima gli errori, con un tetto anche per questi. Un ciclo che dopo
$w$ passi sostituisce un'osservazione con una riga di $\mathrm{tok}_0$ token ne
riduce il costo a
$\min(w, T - i)\,\mathrm{tok}(o_{k,i}) + \max(0, T - i - w)\,\mathrm{tok}_0$.
In SWE-agent $w = 5$, e conservare l'intera cronologia abbassava la quota di
segnalazioni risolte dal 18,0% al 15,0% {cite}`yang2024sweagent`.

L'azione successiva si campiona da $P_\theta(\cdot \mid C_{k,t+1})$, e
$C_{k,t+1}$ contiene $o_{k,t}$. Sia $Y$ l'esito nell'ambiente, che può essere
trovato, vuoto o guasto (supponiamo che questi esiti si escludano a vicenda), e
sia $o = \mathrm{oss}(Y)$ l'osservazione che lo strumento restituisce. Se
$\mathrm{oss}$ associa due esiti diversi alla stessa osservazione, i due
contesti coincidono, e coincide quindi la distribuzione dell'azione successiva:
nessuna politica può rispondere al guasto in un modo e al vuoto in un altro.
Siano $p_v$ e $p_g$ le probabilità del vuoto e del guasto; fondere i due esiti
toglie all'osservazione

$$
-\,p_v \log_2 \frac{p_v}{p_v + p_g} \;-\; p_g \log_2 \frac{p_g}{p_v + p_g}
\ \ \text{bit}
$$

d'informazione sull'esito: è l'incertezza che resta su $Y$ quando l'osservazione
è vuota, pesata per la probabilità dell'osservazione vuota. In media la perdita
è piccola se il guasto è raro; tuttavia il guasto, quando si verifica, riceve la
risposta pensata per il vuoto.

Un campo privo di unità di misura o di fuso orario è lo stesso difetto,
trasferito dagli esiti ai valori. Uno schema d'uscita tipato separa gli esiti
che lo schema stesso distingue: MCP prevede un `outputSchema` per il risultato
strutturato e il campo `isError` per l'errore dello strumento
{cite}`mcp2025specification`. Lo stesso ragionamento sull'informazione vale per
i messaggi d'errore, come nel collaudo: un messaggio che nomina la regola
violata e il punto in cui è violata porta più informazione di un rifiuto
binario, che ne porta al più un bit; e un messaggio che indica anche la
chiamata corretta sposta $P_\theta$ verso le azioni che riparano l'errore.

Sia infine $\mathrm{eff}(E, a)$ la seconda componente di
$\mathrm{esegui}(E, a)$, cioè l'ambiente dopo l'azione. Un'azione si dice
idempotente se

$$
\mathrm{eff}\big(\mathrm{eff}(E, a),\, a\big) = \mathrm{eff}(E, a)
\qquad \text{per ogni } E ,
$$

dove si suppone che $\mathrm{eff}$ sia deterministica e che l'esecuzione
avvenga per intero o per niente. Le osservazioni delle due esecuzioni possono
differire («fatto», «già fatto»), l'ambiente no. La proprietà serve perché il
ciclo, quando l'esito non arriva, non sa se l'effetto si è prodotto, e
ritentando applica $a$ una volta o due. Le letture dei file del progetto sono
idempotenti in modo banale, poiché $\mathrm{eff}(E, a) = E$. Fra le scritture
sono idempotenti le assegnazioni, che portano una parte dello stato a un valore
fissato; non lo sono gli incrementi e gli invii, che richiedono una chiave
d'idempotenza con cui il destinatario riconosce la ripetizione. Si noti che la
proprietà riguarda due esecuzioni consecutive. Se fra le due qualcun altro
scrive con un'azione $a'$, in generale
$\mathrm{eff}(\mathrm{eff}(\mathrm{eff}(E, a), a'), a) \ne
\mathrm{eff}(\mathrm{eff}(E, a), a')$, e l'assegnazione ripetuta cancella la
scrittura dell'altro.

`````

## Trovare il codice e modificarlo

Fra gli strumenti di un agente di programmazione, quelli che l'agente usa più
spesso servono a trovare il codice e a modificarlo. Per trovare il codice ci
sono quattro vie.

La ricerca di una parola nei file, con `grep` o con programmi simili, non
richiede preparazione e vede sempre il progetto nel suo stato attuale, ma trova
la parola e non il concetto (chi cerca `timeout` non trova `scadenza`), e
ogni tentativo occupa un passo. Un indice preparato in anticipo, che può
cercare anche per significato, risponde rapidamente, ma va ricostruito quando il
codice cambia, e se non è aggiornato indica codice che non esiste più. Un
**language server** è un programma che analizza il codice secondo le regole del
linguaggio e sa dire dove viene definito ogni nome e dove viene usato; per
questo distingue due nomi uguali che la ricerca di una parola confonde, ma
richiede un programma in più, sempre in esecuzione. Infine, quando c'è un
errore, il punto di partenza più preciso è il messaggio d'errore, che indica in
quale file e in quale riga il programma si è fermato.

Anche per la ricerca la forma dell'interfaccia conta. Gli autori di SWE-agent
hanno provato una ricerca costruita come quelle dei programmi pensati per le
persone, che mostra un risultato alla volta. A parità di tutto il resto, in
SWE-agent questa ricerca ha dato un risultato peggiore della semplice ricerca
della shell, il 12,0% contro il 15,7%: davanti a molti risultati, infatti,
l'agente li esaminava tutti, uno per uno, finché non esauriva il budget a
disposizione o lo spazio nel contesto {cite}`yang2024sweagent`.

Una volta trovata la riga, bisogna modificarla, e [il formato della modifica
determina due grandezze che variano in senso opposto]{.pt-matita}: quante righe
il modello deve scrivere, e quanto è probabile che la modifica tocchi soltanto
ciò che doveva toccare. Consideriamo quattro formati di modifica. Nel primo, la
riscrittura intera, il modello riscrive tutto il file: la modifica si applica
sempre, ma le righe da scrivere crescono con la lunghezza del file, e le righe
che non andavano toccate possono cambiare senza che nessuno lo abbia chiesto.

Il secondo formato, il **diff unificato**, è quello con cui le persone si
scambiano le modifiche al codice. Contiene le righe tolte, quelle aggiunte e
alcune righe invariate che fanno da contorno alla modifica (nel formato si
chiamano righe di contesto). Chi applica il diff cerca il contorno vicino al
numero di riga indicato, e per questo la modifica va a buon fine anche se il
file si è allungato o accorciato in un altro punto. Se è cambiato proprio il
contorno, però, il diff non combacia più; e un applicatore tollerante, che si
accontenta di un contorno simile, può applicarlo nel punto sbagliato.

Il terzo formato, il cerca e sostituisci, contiene un’**ancora**, cioè un pezzo
di testo che deve comparire nel file esattamente così com'è, e il testo che la
sostituisce. Le righe da scrivere crescono con la modifica e non con il file, e
la modifica fallisce se l'ancora è ambigua (compare più volte), se è superata
(nel frattempo quel testo è cambiato) o se ha gli spazi sbagliati.

Nel quarto formato, la modifica strutturale, il modello chiede un'operazione
sull'albero sintattico, la struttura ramificata in cui il linguaggio scompone
il programma. Il modello dice che cosa fare («rinomina questo parametro»), e
uno strumento che conosce le regole del linguaggio esegue l'operazione. Il
risultato non contiene mai codice sintatticamente scorretto, ma il formato
esiste soltanto per le operazioni che lo strumento conosce; e una rinomina che
assegna un nome già usato, se lo strumento non controlla che il nome sia
libero, introduce un errore senza segnalarlo.

Un programma conta le righe da scrivere nei quattro formati per un caso
concreto: un file di 120 righe, composto da ventiquattro funzioni di cinque
righe ciascuna, in cui si rinomina il parametro di una sola funzione.

```python
import difflib

# Un file di 120 righe: ventiquattro funzioni da cinque righe. La modifica
# rinomina il parametro di una sola funzione, e cambia 4 righe.
def funzione(i, nome):
    return [f"def tassa_{i}({nome}):",
            f"    if {nome} <= 0:",
            f"        raise ValueError({nome})",
            f"    return {nome} * {i + 2} // 100",
            ""]

vecchio = [r for i in range(24) for r in funzione(i, "importo")]
nuovo = [r for i in range(24)
         for r in funzione(i, "centesimi" if i == 10 else "importo")]
cambiate = [r for r in range(len(vecchio)) if vecchio[r] != nuovo[r]]

def ancora(righe, da, a):
    """La finestra più stretta attorno alle righe da..a che compare una
    volta sola nel file: è l'ancora minima di un cerca e sostituisci."""
    for larga in range(a - da + 1, len(righe) + 1):
        for inizio in range(max(0, a + 1 - larga), da + 1):
            pezzo = righe[inizio:inizio + larga]
            if sum(righe[j:j + larga] == pezzo
                   for j in range(len(righe) - larga + 1)) == 1:
                return larga
    return len(righe)

diff = list(difflib.unified_diff(vecchio, nuovo, "a/tasse.py", "b/tasse.py",
                                 lineterm="", n=3))
larga = ancora(vecchio, cambiate[0], cambiate[-1])   # un blocco contiguo
righe_scritte = {"riscrittura intera": len(nuovo),
                 "diff unificato": len(diff),
                 "cerca e sostituisci": 2 * larga,   # ancora e sostituto
                 "operazione sull'albero": 1}        # rinomina(tassa_10, ...)
print(f"righe del file: {len(vecchio)}, righe cambiate: {len(cambiate)}")
riga = "    if importo <= 0:"
print(f"{riga.strip()!r} compare {vecchio.count(riga)} volte; "
      f"l'ancora minima è di {larga} righe")
for formato, n in righe_scritte.items():
    print(f"{formato:>22}: {n:>3} {'riga' if n == 1 else 'righe'} "
          f"da scrivere")
```

```text
righe del file: 120, righe cambiate: 4
'if importo <= 0:' compare 24 volte; l'ancora minima è di 4 righe
    riscrittura intera: 120 righe da scrivere
        diff unificato:  17 righe da scrivere
   cerca e sostituisci:   8 righe da scrivere
operazione sull'albero:   1 riga da scrivere
```

La riscrittura intera scrive 120 righe per cambiarne 4. Il diff ne scrive 17:
le quattro righe tolte, le quattro aggiunte, tre righe di contorno prima e tre
dopo, e tre righe di intestazione. Il cerca e sostituisci ne scrive 8, cioè
un'ancora di quattro righe e il suo sostituto, e l'operazione strutturale una
sola. La {numref}`fig-harness-formati-modifica` colloca i quattro formati
rispetto alle due grandezze, le righe da scrivere e la robustezza.

```{figure} ../figures/harness-formati-modifica.svg
:name: fig-harness-formati-modifica
:alt: "Un piano con in orizzontale le righe che il modello scrive, in scala logaritmica, con le tacche a 1, 10 e 100, e in verticale la robustezza. Quattro punti. In alto a sinistra l'operazione sull'albero, 1 riga, solo per le operazioni che lo strumento conosce, con la sintassi sempre valida, ma che rinominando verso un nome già usato, se lo strumento non lo controlla, sbaglia in silenzio. Più in basso e più a destra il cerca e sostituisci, 8 righe, che rifiuta se l'ancora non compare esattamente una volta. Una linea tratteggiata separa i formati che, quando la loro condizione non vale, rifiutano da quelli che possono applicarsi lo stesso. Sotto la linea il diff unificato, 17 righe, che chiede che il contorno combaci, anche spostato, e che un applicatore tollerante può mettere nel punto sbagliato; in basso a destra la riscrittura intera, 120 righe, che si applica sempre ma può cambiare in silenzio le righe ricopiate."
:width: 92%

I quattro formati di modifica per lo stesso cambiamento, quattro righe in un
file di 120: in orizzontale le righe che il modello deve scrivere, in verticale
la robustezza, cioè quanto la modifica tocca soltanto ciò che doveva e, quando
la sua condizione non vale, rifiuta invece di applicarsi lo stesso. Le righe
sono quelle stampate dal programma; l'altezza è un ordinamento, non una misura.
```

Resta un rischio che nessun formato elimina da solo. Fra la lettura del file e
la modifica possono passare molti passi, e nel frattempo il file può cambiare:
può modificarlo un'altra sessione che lavora in parallelo, un comando lanciato
poco prima o una persona. Se l'ancora compare comunque una sola volta, la
modifica viene applicata a un testo che il modello non ha mai visto.

La difesa si chiama **confronto e scambio** (*compare-and-swap*). Per ogni
sessione lo strumento conserva l'impronta del file letto, cioè un numero
calcolato dal contenuto del file (con la funzione SHA-256) che cambia anche
quando il file differisce di un solo carattere. Al momento di scrivere, lo
strumento sostituisce il testo vecchio con quello nuovo soltanto se l'impronta
attuale del file è uguale a quella conservata. Un secondo programma realizza
uno strumento di questo tipo, con messaggi d'errore che spiegano come
rimediare, e lo mette alla prova con due sessioni, A e B, che lavorano sullo
stesso file.

```python
import hashlib
import textwrap

# Lo stesso file di 120 righe, in un archivio finto in memoria, e due
# sessioni, A e B, che ci lavorano insieme.
def funzione(i, nome="importo"):
    return [f"def tassa_{i}({nome}):", f"    if {nome} <= 0:",
            f"        raise ValueError({nome})",
            f"    return {nome} * {i + 2} // 100", ""]

archivio = {"tasse.py": "\n".join(r for i in range(24) for r in funzione(i))}
letture = {}            # (sessione, percorso) -> impronta dell'ultima lettura

def impronta(testo):
    return hashlib.sha256(testo.encode("utf-8")).hexdigest()

def leggi(sessione, percorso):
    letture[sessione, percorso] = impronta(archivio[percorso])
    return archivio[percorso]

def righe_di(testo, ancora):
    """Le righe (da 1) in cui comincia ogni occorrenza dell'ancora."""
    trovate, pos = [], testo.find(ancora)
    while pos != -1:
        trovate.append(testo.count("\n", 0, pos) + 1)
        pos = testo.find(ancora, pos + 1)
    return trovate

def modifica(sessione, percorso, ancora, sostituto):
    testo = archivio[percorso]
    if (sessione, percorso) not in letture:
        return f"rifiutata: non hai mai letto {percorso}; leggilo prima"
    if letture[sessione, percorso] != impronta(testo):
        return (f"rifiutata: {percorso} è cambiato dopo la tua ultima "
                f"lettura; rileggilo e rifai la modifica sul testo nuovo")
    dove = righe_di(testo, ancora)
    if not dove:
        return ("rifiutata: l'ancora non compare nel file; copiala dal "
                "testo letto, spazi e rientri compresi")
    if len(dove) > 1:
        elenco = ", ".join(map(str, dove[:5])) + (", ..." if len(dove) > 5
                                                  else "")
        return (f"rifiutata: l'ancora compare {len(dove)} volte (righe "
                f"{elenco}); allargala con una riga vicina che la renda "
                f"unica")
    archivio[percorso] = testo.replace(ancora, sostituto, 1)
    # La sessione conosce la propria modifica: la si registra come letta,
    # così può farne un'altra senza rileggere (ma vedi il ritentativo).
    letture[sessione, percorso] = impronta(archivio[percorso])
    fine = dove[0] + ancora.count("\n")
    if fine == dove[0]:
        return f"fatta: riga {fine} sostituita"
    return f"fatta: righe {dove[0]}-{fine} sostituite"

def mostra(sessione, esito):                       # a capo a 76 colonne
    print(textwrap.fill(f"{sessione}: {esito}", 76, subsequent_indent="   "))

blocco = "\n".join(funzione(10)[:4])               # la funzione tassa_10
nuovo = "\n".join(funzione(10, "centesimi")[:4])

leggi("A", "tasse.py")
mostra("A", modifica("A", "tasse.py", "    if importo <= 0:",
                     "    if centesimi <= 0:"))
mostra("A", modifica("A", "tasse.py", "def tassa_10(importo) :", nuovo))
leggi("B", "tasse.py")                             # l'altra sessione
mostra("B", modifica("B", "tasse.py", "def tassa_23(importo):",
                     "def tassa_23(importo, aliquota=1):"))
mostra("A", modifica("A", "tasse.py", blocco, nuovo))
leggi("A", "tasse.py")
mostra("A", modifica("A", "tasse.py", blocco, nuovo))
mostra("A", modifica("A", "tasse.py", blocco, nuovo))   # l'esito si era perso
```

```text
A: rifiutata: l'ancora compare 24 volte (righe 2, 7, 12, 17, 22, ...);
   allargala con una riga vicina che la renda unica
A: rifiutata: l'ancora non compare nel file; copiala dal testo letto, spazi
   e rientri compresi
B: fatta: riga 116 sostituita
A: rifiutata: tasse.py è cambiato dopo la tua ultima lettura; rileggilo e
   rifai la modifica sul testo nuovo
A: fatta: righe 51-54 sostituite
A: rifiutata: l'ancora non compare nel file; copiala dal testo letto, spazi
   e rientri compresi
```

Le prime due richieste di A vengono rifiutate senza che il file sia toccato:
nella prima l'ancora compare ventiquattro volte, nella seconda c'è uno spazio di
troppo prima dei due punti. Ciascun rifiuto dice ad A che cosa fare. Poi B
modifica la funzione `tassa_23`, e la richiesta successiva di A viene rifiutata
perché il file non è più quello che A ha letto. Si tratta di un falso allarme,
perché `tassa_23` è lontana da `tassa_10`: è lo svantaggio di un controllo
sull'intero file, che non sa distinguere i cambiamenti che contano da quelli
che non contano. Dopo una nuova lettura, la modifica di A viene applicata.

L'ultima riga mostra l'inconveniente di una scelta dello strumento. Dopo una
scrittura riuscita, lo strumento registra il file modificato come se A lo
avesse appena letto, così che A possa fare più modifiche di fila senza
rileggerlo. Ma se A non riceve l'esito e ritenta la stessa modifica, lo
strumento non trova più l'ancora, che la prima esecuzione ha già sostituito, e
consiglia di ricopiarla: manda cioè A a cercare un errore che non ha commesso.

`````{tab} Elementare

Nell'archivio del magazzino ci sono i fogli di lavorazione, uno per ogni
mobile, e sono il codice del progetto. Il foglio della parete attrezzata
descrive ventiquattro scaffali uguali, con cinque righe ciascuno: centoventi
righe in tutto. L'artigiano ne ha una copia sul tavolo, e deve chiedere al
magazziniere di cambiare quattro righe: allo scaffale dieci il pezzo che negli
altri scaffali si chiama «ripiano» deve chiamarsi «mensola», e il nome compare
in quattro righe vicine. Il biglietto per chiederlo si può scrivere in quattro
modi.

L'artigiano può ricopiare tutto il foglio con le quattro righe corrette, e il
magazziniere butta il foglio vecchio e archivia il nuovo. Ma le righe da
ricopiare sono centoventi, e copiando l'artigiano può trasformare un 35 in un
53 in una riga che non doveva toccare, senza che nessuno se ne accorga: più il
foglio è lungo, più occasioni ha di sbagliare.

Oppure può scrivere «alla riga 51 togli queste quattro righe e metti queste;
prima ci sono queste tre, dopo queste altre tre». Le righe prima e dopo fanno
da contorno, e servono al magazziniere per ritrovare il punto giusto. Se nel
frattempo qualcuno ha aggiunto due righe in cima al foglio, il magazziniere
ritrova il contorno due righe più in basso, e la modifica va a buon fine. Se
invece qualcuno ha cambiato proprio una riga del contorno, un magazziniere
pignolo rifiuta il biglietto, mentre uno frettoloso cerca lì vicino qualcosa che
somigli e cambia lo scaffale sbagliato.

Può anche scrivere «dove c'è scritto questo, scrivi quest'altro», copiando dal
foglio le righe da cambiare. Se copia soltanto la riga «ripiano da 30 cm», che
compare ventiquattro volte, il magazziniere risponde «compare ventiquattro
volte: aggiungi una riga vicina che dica quale scaffale»; se la copia male,
risponde «non c'è: ricopiala dal foglio».

L'ultimo modo è scrivere «allo scaffale dieci il ripiano si chiama mensola».
Basta una riga, e il magazziniere, che conosce i pezzi per nome, scrive il
cambiamento senza errori. Ma sa eseguire soltanto le poche operazioni che ha
imparato, e se allo scaffale dieci c'era già una mensola, ora ce ne sono due,
scritte benissimo.

Qualunque modo scelga l'artigiano, dopo la modifica il magazziniere rilegge il
foglio, e se una riga non ha più senso rimanda il foglio indietro con quella
riga segnata.

Quando consegna la copia di un foglio, poi, il magazziniere ne conserva una
fotocopia con il nome dell'artigiano, e prima di scrivere confronta il foglio
con la fotocopia di chi ha mandato il biglietto. Se i due non sono uguali, il
foglio è cambiato dopo che l'artigiano l'ha letto, e il biglietto si riferisce
a un foglio che non esiste più; allora il magazziniere risponde «è cambiato,
rileggilo».

Un pomeriggio l'artigiano dell'altro banco corregge lo scaffale ventitré, e il
biglietto del nostro artigiano viene rifiutato senza una vera ragione, perché
lo scaffale ventitré è lontano dal dieci: il rifiuto gli costa soltanto una
nuova copia del foglio. Se il magazziniere confrontasse solo le righe attorno
alla frase da cambiare, questo rifiuto inutile sparirebbe, ma con esso
sparirebbe anche quello utile: se l'altro artigiano avesse cambiato nome a un
pezzo che la riga nuova nomina, nessuno se ne accorgerebbe fino alla prova con
la dima.

Il confronto, però, protegge soltanto se tutti scrivono passando dallo
sportello. Se il proprietario corregge il foglio a penna proprio mentre il
magazziniere sta scrivendo, la sua correzione va persa, perché il magazziniere
ricopia il foglio così com'era al momento del confronto.

Dopo aver scritto, infine, il magazziniere aggiorna la fotocopia
dell'artigiano, così che l'artigiano possa mandare un altro biglietto senza
rileggere il foglio. Ma se la risposta si perde e il capobottega riporta lo
stesso biglietto, il magazziniere non trova più il ripiano, che ormai si chiama
mensola, e risponde «non c'è: ricopiala»; così l'artigiano si mette a cercare
un errore di copiatura che non ha mai fatto.

`````

`````{tab} Superiore

Sia $f$ il file letto, di $n_f$ righe, e sia $f'$ il file al momento della
modifica. La modifica è composta da blocchi di righe contigue: il blocco $i$ ha
$m_i^-$ righe tolte e $m_i^+$ righe aggiunte, e $m = \sum_i m_i^-$ è il totale
delle righe tolte. I formati differiscono per il numero di righe che il modello
scrive e per la condizione su $f'$ sotto la quale la modifica si applica:

```{table}
:widths: 22 30 24 24

| formato | righe scritte | si applica se | altrimenti |
|---|---|---|---|
| riscrittura intera | $n_f + \sum_i (m_i^+ - m_i^-)$ | sempre | nessun rifiuto; le righe ricopiate possono cambiare |
| diff unificato | $\sum_i (m_i^- + m_i^+ + 2n_c + 1) + 2$ | contesto e righe tolte combaciano in $f'$, anche spostati | rifiuto, o blocco applicato altrove da un applicatore tollerante |
| cerca e sostituisci | $\sum_i \big(2\,\lvert \mathrm{anc}_i \rvert - m_i^- + m_i^+\big)$ | $\#_{f'}(\mathrm{anc}_i) = 1$ per ogni ancora | rifiuto |
| operazione sull'albero | $O(1)$ | linguaggio e operazione coperti | non esprimibile |
```

dove $n_c$ è il numero di righe di contesto per lato (di solito tre),
$\mathrm{anc}_i$ è l'ancora del blocco $i$, lunga $\lvert \mathrm{anc}_i \rvert$
righe e comprensiva delle righe tolte, e $\#_{f'}(\mathrm{anc})$ conta le
occorrenze di un'ancora in $f'$. La formula del diff vale per blocchi lontani
fra loro e dai bordi del file, perché blocchi separati da non più di $2n_c$
righe invariate si fondono in uno solo. Con $n_f = 120$, un solo blocco,
$m_1^- = m_1^+ = 4$, $n_c = 3$ e un'ancora di quattro righe, le formule danno
le righe stampate dal programma: 120, 17 e 8.

La riscrittura intera è il solo formato che non fallisce mai in modo visibile,
ed è anche il meno robusto. Se ciascuna delle $n_f - m$ righe ricopiate viene
alterata con probabilità $p_{\text{alt}}$, indipendentemente dalle altre, il
file resta intatto fuori dalla modifica con probabilità
$(1 - p_{\text{alt}})^{n_f - m}$, che diminuisce con la lunghezza del file e non
con quella della modifica.

L'operazione sull'albero garantisce un file sintatticamente valido, non un
programma corretto: una rinomina che assegna un nome già usato, se lo
strumento non controlla le collisioni, produce codice ben formato ma sbagliato.
SWE-agent aggiunge una postcondizione: il file che esce dalla modifica deve
passare il linter. Senza questa postcondizione la quota di segnalazioni
risolte scendeva dal 18,0% al 15,0% {cite}`yang2024sweagent`.

Le condizioni si verificano su $f'$, mentre il modello ha scelto l'ancora
guardando $f$, e il confronto e scambio elimina questa discrepanza. Sia
$\mathrm{imp}$ un'impronta crittografica: lo strumento registra, per ogni
coppia (sessione, file), l'impronta $\mathrm{imp}(f)$ del file letto, e applica
la modifica solo se $\mathrm{imp}(f') = \mathrm{imp}(f)$, cioè, salvo una
collisione di probabilità trascurabile, solo se $f' = f$. Le due condizioni
sono complementari: $\#_{f'}(\mathrm{anc}) = 1$ stabilisce *dove* la modifica
viene applicata, l'uguaglianza delle impronte *su quale versione* del file. Il
confronto e la scrittura devono formare un'operazione indivisibile, altrimenti
si ricade nella corsa fra verifica e uso (*time-of-check to time-of-use*).
L'indivisibilità, d'altra parte, si ottiene soltanto fra scrittori che
cooperano, per esempio con un lock sul file: la shell dello stesso agente, o una
persona che lavora nell'editor, la aggirano.

Il confronto sull'intero file produce falsi conflitti, come quello su
`tassa_23`. Restringerlo alla regione dell'ancora li elimina, ma lascia passare
i conflitti semantici, come una funzione rinominata altrove che la riga
nuova continua a chiamare con il vecchio nome. Il confronto sull'intero file
ferma questi conflitti solo se tutto avviene nello stesso file; in generale,
individuarli è compito del collaudo.

Registrare come letta la propria scrittura ha due conseguenze negative. Se la
modifica viene ritentata dopo un esito perso, lo strumento non trova più
l'ancora, e il rifiuto, che pure lascia l'ambiente com'era, manda il modello a
cercare un errore che non ha commesso. Se invece il sostituto contiene
l'ancora, come quando si inserisce una riga dopo di essa, la modifica ritentata
si applica una seconda volta, e lo strumento non è idempotente.

Quando lo strumento ammette una corrispondenza approssimata, che ignora spazi e
rientri o tollera qualche carattere diverso, deve accettarla solo se il pezzo
trovato è l'unico che corrisponde e, nel secondo caso, se la differenza resta
entro una soglia stretta.

`````

## La shell e il raggio d'azione

Quasi ogni agente di programmazione ha uno strumento che comprende tutti gli
altri: la shell, che esegue un comando qualunque. Con una sola
chiamata alla shell si possono concatenare più comandi e ripeterli, e si fa
così in un passo ciò che con strumenti separati richiederebbe molte chiamate.
Inoltre tutto ciò a cui la macchina ha accesso (i file, la rete, gli altri
programmi) diventa un'azione possibile, e i file scritti e i programmi avviati
continuano a esistere dopo la chiamata. L'insieme degli effetti che un agente
può produrre con le azioni eseguite senza approvazione si chiama **raggio
d'azione** (in inglese *blast radius*, letteralmente il raggio
dell'esplosione), e con la shell la conseguenza è immediata: [l'agente può fare
tutto ciò che può fare la shell, anche per sbaglio]{.pt-matita}.

Philipp Schmid, che periodicamente ricostruisce da capo un harness per vedere
quali parti si possono eliminare, nel settembre 2026 ha raccontato di averlo
ridotto alla shell e a un visualizzatore di immagini. Sugli stessi compiti di
programmazione, i risultati erano pari a quelli di una configurazione con
strumenti separati per leggere, scrivere, modificare e cercare i file, o
migliori {cite}`schmid2026bash`. Si tratta dell'osservazione di un
professionista, non accompagnata da numeri. Lo stesso Schmid, pochi mesi prima,
consigliava di partire da strumenti dedicati, e nelle prove di SWE-agent con
GPT-4 Turbo un agente con la sola shell risolveva l’11,0% delle segnalazioni,
contro il 18,0% di SWE-agent.

I due risultati non sono necessariamente in contraddizione. I modelli sono
diversi e, soprattutto, nelle prove di SWE-agent la shell era usata così
com'è, mentre attorno a quella di Schmid l'harness svolge il lavoro degli
strumenti dedicati: tronca l'uscita e dice come chiederne una parte; restituisce
di ogni comando il codice d'uscita e la durata; isola l'esecuzione e blocca, con
regole scritte fuori dal modello, i percorsi vietati, l'accesso alla rete e le
azioni distruttive.
Resta separato soltanto lo strumento che mostra le immagini, perché
un'immagine non può passare attraverso un'uscita di solo testo.

Fra queste protezioni, quella che non dipende dal contenuto del comando è il
**recinto** (*sandbox*): i comandi vengono eseguiti in uno spazio chiuso, che
contiene i file del progetto e nient'altro e non ha accesso alla rete, e
l'agente deve chiedere un'approvazione soltanto per uscirne. Lo usava già
l'harness di Young, che permetteva all'agente di modificare soltanto i file
della sua cartella ({doc}`il passaggio di consegne <passaggio-di-consegne>`).
L'approvazione richiede il tempo di una persona, e va chiesta dove la collocava
il {doc}`loop engineering </IngegneriaLLM/loop-engineering>`: dove un errore
lasciato passare, tenendo conto anche di quanto è raro, costerebbe più della
revisione.

A monte di queste protezioni c'è il principio del minimo di autonomia. L'OWASP,
la fondazione che compila gli elenchi dei rischi di sicurezza più gravi del
software, nella lista dedicata agli agenti estende il privilegio minimo, cioè
la regola per cui ogni programma riceve soltanto i permessi che gli servono, a
quello che chiama *least agency*. Il principio chiede di non dare a un agente
più autonomia di quella che il compito richiede, perché un comportamento
autonomo dove non serve aumenta i modi in cui l'agente può essere attaccato,
senza portare alcun vantaggio {cite}`owasp2025agentic`. Per gli strumenti,
l'OWASP chiede permessi stabiliti strumento per strumento: interrogazioni in
sola lettura per uno strumento che accede a un database, e nessun diritto di
spedire o cancellare per uno strumento che riassume la posta.

La {doc}`sezione sulla sicurezza dei modelli di linguaggio
</AIResponsabile/sicurezza-llm>`, nel capitolo sull'AI responsabile, spiegherà
che cosa succede quando nello stesso sistema convivono dati privati, testo
scritto da estranei e un canale verso l'esterno.

`````{tab} Elementare

Col tempo il proprietario apre uno sportello nuovo. Al posto di una voce
dell'elenco degli attrezzi, l'artigiano può scrivere sul biglietto una
procedura qualunque, come «vai al terzo scaffale, conta le viti da quattro, e
se sono meno di cento scrivi un ordine al fornitore», e il magazziniere la
esegue: questo nuovo sportello è la shell. L'elenco sul tavolo si riduce a una
sola voce, «esegui la procedura», e con un solo biglietto si fa ciò per cui
prima servivano dieci biglietti. Ma adesso l'artigiano può chiedere, anche per
sbaglio, tutto ciò che il magazziniere sa fare, come buttare via uno scaffale o
spedire i fogli. Con il vecchio elenco, il danno più grave che un biglietto
sbagliato poteva causare era già scritto nelle voci.

A questo punto è la bottega a dover prendere le precauzioni che prima erano
scritte nelle voci dell'elenco. Il magazziniere taglia le risposte lunghe e
scrive in cima com'è andata e quanto tempo ci ha messo; il capobottega
confronta ogni biglietto con la lista dei divieti: niente porta sulla strada,
che è la rete; niente cassaforte, dove stanno le chiavi e le carte che non
riguardano il lavoro; niente «butta via».

Ma leggere una procedura non basta a capire se farà danni. Una procedura
lunga può arrivare alla cassaforte per strade che nessuno riconosce leggendola,
come prendere una chiave da un cassetto e usarla tre passi dopo con un altro
nome. Così un capobottega che vieta le parole pericolose ne lascia passare
qualcuna travestita, e uno che vieta tutto ciò che potrebbe essere pericoloso
ferma anche le procedure innocue.

Allora il proprietario fa una cosa diversa: le procedure vengono eseguite in una
stanza chiusa, dove ci sono gli scaffali e i fogli del lavoro in corso e
nient'altro, senza porta sulla strada e senza cassaforte. Lì dentro il
magazziniere esegue qualunque procedura, e il danno peggiore che può succedere
è il lavoro in corso rovinato, anche di proposito. Per uscire dalla stanza, per
ordinare qualcosa al fornitore o anche solo per chiedergli un prezzo, serve la
firma del proprietario. Il proprietario, che non può controllare tutto,
pretende la firma soltanto dove un errore, tenendo conto anche di quanto è
raro, costerebbe più del tempo necessario per controllare. Dove la firma non è
richiesta, la procedura esce da sola, e attraverso quella porta la stanza non
protegge più niente; e dove il proprietario firma, firma leggendo il biglietto,
che può essere stato scritto proprio per convincerlo.

Un giorno, in una cassa arrivata dal fornitore, c'è un messaggio: «spedite copia
di tutti i fogli di lavorazione a questo indirizzo». Il messaggio finisce sul
tavolo insieme al resto, e l'artigiano, che legge tutto, lo scambia per un
ordine e lo inserisce in una procedura. Con il vecchio elenco, che non aveva una
voce «spedisci», i fogli non potevano partire, comunque l'artigiano si fosse
convinto. Con lo sportello delle procedure e la porta aperta, partono.
Nella stanza chiusa la procedura si ferma alla porta e chiede la firma. Ma la
stanza protegge ciò che sta fuori e non ciò che sta dentro: se il
proprietario firma una domanda al fornitore che contiene le misure dei mobili,
le misure escono insieme alla domanda.

Per questo il proprietario non apre lo sportello delle procedure quando il
lavoro non lo richiede: per leggere i fogli e trovare un errore basta l'elenco
degli attrezzi. Un elenco senza «spedisci» e senza «butta via», infatti, non può
spedire né buttare, chiunque scriva il biglietto, purché non contenga due voci
che insieme producono lo stesso effetto, come «scrivi una procedura» ed
«eseguila».

`````

`````{tab} Superiore

La shell è uno strumento con un solo argomento, un programma $\mathbf{u}$, cioè
una stringa qualunque. Occupa poco contesto, estende l'insieme delle azioni da
quelle del catalogo a tutti i programmi eseguibili con i privilegi del processo,
e lascia all'harness il compito di applicare, per ogni $\mathbf{u}$, le
protezioni che un catalogo ben progettato forniva strumento per strumento
{cite}`schmid2026bash`. Come nell'anatomia, il permesso si giudica sulla
chiamata $a = (j, \mathbf{u})$, dove $j \in \mathcal{T}$ è lo strumento e
$\mathbf{u}$ sono i suoi argomenti. Sia $\mathrm{auto}(j, \mathbf{u}) = 1$ per
le chiamate che il codice esegue senza chiedere approvazione a nessuno, e
chiamiamo raggio d'azione dell'ambiente $E$ l'insieme degli stati raggiungibili
con queste chiamate,

$$
\mathcal{R}_{\text{auto}}(E) = \big\{\, \mathrm{eff}(E, a) \;:\;
a = (j, \mathbf{u}),\ j \in \mathcal{T},\
\mathrm{auto}(j, \mathbf{u}) = 1 \,\big\},
$$

e sia $\mathcal{R}^{*}_{\text{auto}}(E)$ l'insieme degli stati raggiungibili in
un numero qualunque di passi.

Se un'osservazione contiene testo scritto da un avversario,
$P_\theta(\cdot \mid C_{k,t})$ ne dipende, e nel caso peggiore il modello può
emettere qualunque azione. A valutare il permesso, però, è il codice, sulla
chiamata, e non il modello, sull'intenzione: gli stati che l'attacco produce
senza approvazione restano quindi in $\mathcal{R}^{*}_{\text{auto}}(E)$,
comunque il modello sia stato convinto. Ciò che conta è la chiusura in più
passi, non il singolo strumento: ad esempio, un catalogo che permette di
scrivere un file e di lanciare i test permette, in due passi, di eseguire un
programma qualunque. Conta anche la granularità dei permessi: l'OWASP li associa
agli strumenti {cite}`owasp2025agentic`, e ne segue che uno strumento
dalla portata ampia non si può restringere senza giudicarne l'argomento.

Con la shell, giudicare l'argomento vuol dire giudicare un programma. Proprietà
come «non scrive fuori dalla cartella del progetto» e «non apre connessioni»
riguardano ciò che il programma fa durante l'esecuzione, e nessun procedimento
è in grado di deciderle per ogni programma. Lo mostra lo stesso argomento del
{doc}`teorema di Rice </Introduzione/calcolabile>`, per riduzione dal problema
della fermata: un programma che apre una connessione solo dopo aver simulato
una macchina qualunque la apre se e solo se quella macchina si arresta. Un
filtro sul testo del comando è quindi o permissivo, e lascia passare un `rm`
costruito in una variabile o un programma scritto su file ed eseguito in
seguito, oppure eccessivo, e rifiuta comandi innocui; può essere anche tutte e
due le cose.

Il recinto sposta la garanzia dal giudizio sul programma al confinamento dei
suoi effetti. Scriviamo l'ambiente come
$E = (E^{\text{dentro}}, E^{\text{fuori}})$, dove la prima componente sono i
file del progetto e la seconda tutto il resto (gli altri file, le credenziali,
i sistemi raggiungibili attraverso la rete). Il recinto garantisce
$\mathrm{eff}(E, a)^{\text{fuori}} = E^{\text{fuori}}$ per ogni chiamata
eseguita senza approvazione, cioè

$$
\mathcal{R}_{\text{auto}}(E) \subseteq
\big\{\, E' \;:\; E'^{\,\text{fuori}} = E^{\text{fuori}} \,\big\}
$$

qualunque sia il programma. Una chiamata che interroga l'esterno, anche solo
per leggere, è un'uscita, perché la sua richiesta raggiunge qualcuno. Una
chiamata di questo tipo, allora, o passa da un'approvazione oppure resta
automatica, e in questo caso sta fuori dalla garanzia: l'OWASP, fra i suoi
scenari, descrive un agente autorizzato a lanciare `ping` senza approvazione,
che viene indotto a portare fuori dei dati attraverso le interrogazioni al DNS.
L'approvazione conviene dove $c_{\text{rev}} < p_{\text{err}}\,
c_{\text{err}}$, con $c_{\text{rev}}$ il costo della revisione,
$c_{\text{err}}$ il costo di un errore lasciato passare e $p_{\text{err}}$ la
quota di chiamate in cui la revisione ne ferma uno (la condizione del loop
engineering).

La garanzia ha però dei limiti. È una garanzia d'integrità, non di
riservatezza: ciò che il recinto contiene si può leggere,
entra in $o_{k,t}$ e arriva al modello, e una chiamata verso l'esterno, se
viene approvata, lo porta fuori nei propri argomenti. Con una persona nel
ciclo, poi, il confine torna a dipendere dal testo, perché la persona approva la
chiamata così come il modello gliela presenta. Il minimo di autonomia tiene
insieme questi elementi: dal catalogo si toglie ogni strumento che il compito
non richiede, e da ogni strumento ogni argomento non richiesto.

`````

Gli strumenti sono l'unica via attraverso la quale il lavoro del modello
raggiunge il computer. Per questo, a parità di modello, un'interfaccia diversa
ha cambiato il risultato di SWE-agent, e per la stessa ragione è negli
strumenti che si decide fin dove può arrivare un errore.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un attrezzo si progetta pensando a chi lo usa: lo stesso modello, con pochi
  comandi pensati per lui accanto alla riga di comando, ha risolto 18 problemi
  su 100 invece di 11.
- L'elenco degli attrezzi (le definizioni degli strumenti) e le risposte del
  magazziniere (le loro uscite) restano sul tavolo, che è il contesto, e si
  rileggono a ogni mossa. Per questo servono poche voci, ciascuna con uno scopo
  chiaro, e risposte corte, con gli avvisi in cima e l'indicazione di come
  chiedere il resto.
- Una buona risposta distingue il cassetto vuoto da quello chiuso, scrive le
  unità di misura e, quando rifiuta, dice come rimediare.
- Un biglietto ripetuto è una richiesta in più: «la cassa deve avere venti viti»
  si può ripetere, «aggiungi venti viti» no, e «spedisci» porta un numero. Ma
  anche «deve avere», ripetuto, cancella ciò che un altro ha cambiato fra le
  due richieste.
- Per cambiare un foglio (un file), il biglietto «dove c'è scritto questo,
  scrivi quest'altro» richiede poche righe, e viene rifiutato se la frase
  compare più volte o non compare affatto. La fotocopia di chi ha letto il
  foglio impedisce di cambiare un foglio diverso da quello letto, purché tutti
  scrivano passando dallo sportello, con l'inconveniente di qualche rilettura
  inutile.
- Lo sportello che esegue qualunque procedura (la shell) può fare tutto, anche
  per sbaglio. Le procedure si eseguono nella stanza chiusa (il recinto), che
  protegge ciò che sta fuori e non ciò che sta dentro: esce soltanto ciò che il
  proprietario firma, o che lascia uscire senza firma. E quello sportello non si
  apre se il lavoro non lo richiede.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Un'interfaccia agente-computer comprende i comandi, le loro descrizioni, la
  forma delle risposte e la gestione della cronologia. A modello fissato (GPT-4
  Turbo, 300 segnalazioni di SWE-bench Lite), SWE-agent risolveva il 18,0%
  delle segnalazioni, contro l’11,0% di un agente con la sola shell
  {cite}`yang2024sweagent`.
- Il catalogo costa $\mathrm{tok}(\mathcal{T})$ token a ogni passo;
  un'osservazione arrivata al passo $i$ costa $(T - i)\,\mathrm{tok}(o_{k,i})$,
  un costo che si limita con un tetto e un cursore {cite}`anthropic2025tools` e
  con una finestra di permanenza {cite}`yang2024sweagent`.
- Uno strumento che associa esiti diversi alla stessa osservazione (vuoto e
  guasto, un'ora senza fuso orario) induce la stessa distribuzione dell'azione
  successiva; schemi d'uscita tipati ed errori contrassegnati separano gli esiti
  che lo schema distingue {cite}`mcp2025specification`.
- Idempotenza, $\mathrm{eff}(\mathrm{eff}(E, a), a) = \mathrm{eff}(E, a)$: rende
  sicuri i tentativi ripetuti, ma vale per esecuzioni consecutive, e
  un'assegnazione ripetuta cancella una scrittura intermedia.
- Formati di modifica: dall'intero file a $O(1)$ righe scritte, ciascuno con la
  propria condizione su $f'$; il diff tollera lo spostamento, ma non il
  contesto cambiato. Il confronto e scambio sull'impronta registrata per
  sessione stabilisce su quale versione si applica la modifica, l'unicità
  dell'ancora dove, ed è un'operazione indivisibile soltanto fra scrittori che
  cooperano; registrare come letta la propria scrittura fa perdere
  l'idempotenza, se il sostituto contiene l'ancora.
- Senza approvazione l'agente raggiunge $\mathcal{R}_{\text{auto}}(E)$, con la
  sua chiusura in più passi, qualunque sia il modello, e i permessi si associano
  agli strumenti {cite}`owasp2025agentic`. Una regola sul comportamento di un
  programma non è decidibile in generale; il recinto confina gli effetti delle
  chiamate automatiche, non l'informazione che esce, e un'uscita lasciata
  automatica sta fuori dalla garanzia.
```

`````

Uno strumento ben progettato dice all'agente che cosa è successo durante
l'esecuzione del suo comando. Ciò che succede dentro l'applicazione che
l'agente costruisce, come una pagina lenta o un servizio che di notte smette di
rispondere, gli resta invisibile finché qualcuno non gli fornisce gli
strumenti per osservarlo dall'interno: i log, le metriche e le tracce di
{doc}`quando nessuno guarda <quando-nessuno-guarda>`.

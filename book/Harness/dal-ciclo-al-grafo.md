---
titolo_ricerca: "Workflow di agenti: dal ciclo al grafo"
descrizione: "Come si disegna un harness per un lavoro che dura: percorsi
  scritti in anticipo e percorsi scelti dal modello, e il grafo come struttura
  dati."
---
# Dal ciclo al grafo: il disegno di un lavoro che dura

Se si disegna un harness su un foglio, quasi sempre si ottengono delle caselle
collegate da frecce. L'harness di Young ha due caselle: il primo turno e la
sessione di lavoro, che si ripete finché l'elenco delle funzionalità non è
esaurito. Quello di Rajasekaran ne ha tre: il pianificatore, che scrive la
descrizione del prodotto; il costruttore, che lavora una tappa alla volta; il
valutatore, che rimanda indietro il costruttore finché non giudica riuscita la
tappa.

In matematica un insieme di caselle collegate da frecce si chiama **grafo**
(che non ha niente a che vedere con il grafico di una funzione): le caselle
sono i **nodi** e le frecce gli **archi**. Il disegno si trasforma in un
programma quando le caselle diventano parti del codice e le frecce diventano
regole scritte, che stabiliscono quale casella viene dopo. I dati del lavoro,
quelli che passano da una casella all'altra, diventano invece uno stato,
salvato a ogni passo.

## Percorsi scritti e percorsi scelti

Il {doc}`capitolo sugli agenti </Agenti/overview>` ha già distinto, seguendo
Erik Schluntz e Barry Zhang, i *workflow* (i flussi di lavoro) dagli *agenti*
{cite}`schluntz2024agents`. In un workflow il modello e gli strumenti seguono
percorsi decisi in anticipo nel codice; in un agente è il modello a scegliere
da sé i passi da compiere e gli strumenti da usare. Qui la parola «agente» ha
questo senso stretto, il modello che sceglie; l'harness che lo circonda, però,
non scompare.

L'articolo di Schluntz e Zhang descrive cinque schemi di workflow, ciascuno
composto da *chiamate*, cioè da richieste al modello. Nella concatenazione
l'uscita di una chiamata diventa l'ingresso della successiva, con controlli
programmati fra un passo e l'altro, detti *cancelli*. L'instradamento
classifica la richiesta e la manda al percorso specializzato. La
parallelizzazione divide il compito in parti indipendenti, oppure esegue lo
stesso compito più volte per confrontare i risultati. Nell'orchestratore con
esecutori un modello decide al momento, in base alla richiesta, in quali parti
dividere il compito; poi affida le parti ad altre chiamate e ne mette insieme i
risultati. Nel valutatore con ottimizzatore, infine, una chiamata produce la
risposta e la migliora, mentre un'altra la giudica e la rimanda indietro, in un
ciclo.

Il consiglio dell'articolo è di cercare la soluzione più semplice possibile e
di aggiungere complessità soltanto quando serve. L'articolo invita anche alla
prudenza sulle librerie che costruiscono questi schemi al posto tuo: rendono
facile cominciare, ma aggiungono uno strato di codice che nasconde che cosa si
chiede al modello e che cosa il modello risponde. Chi le usa farebbe bene a
capire il codice che c'è sotto.

Un harness per un lavoro lungo combina workflow e agenti. La routine del
{doc}`passaggio di consegne <passaggio-di-consegne>`, ad esempio, è un percorso
scritto: avvia, scegli la voce, lavora, collauda, salva, sempre in
quest'ordine. Dentro la casella «lavora», però, c'è un agente, che decide da sé
quali file aprire e quali comandi lanciare. Il ciclo fra costruttore e
valutatore di Rajasekaran corrisponde allo schema del valutatore con
ottimizzatore, con il contratto di tappa fissato prima di costruire. Nel
progettare un harness, più che scegliere fra un percorso scritto e un
agente, [si tratta di decidere dove passa il confine fra ciò che decide il
codice e ciò che decide il modello]{.pt-matita}.

`````{tab} Elementare

In bottega certi lavori seguono sempre la stessa strada: si taglia, si fora, si
incolla, si vernicia, e fra un banco e l'altro qualcuno controlla che il pezzo
sia a posto prima di passarlo avanti. Altri lavori non hanno una strada fissa.
In un restauro, ad esempio, si comincia smontando il mobile, e solo dopo si sa
che cosa c'è da fare: per questo è l'artigiano a decidere, un passo alla volta.
La strada del primo lavoro è scritta sul tabellone appeso al muro; quella del
secondo la sceglie chi lavora. Una strada scritta si può provare in anticipo,
banco per banco, e si sa quanto costa al massimo; una strada scelta si scopre
soltanto percorrendola.

Sui tabelloni delle botteghe ricorrono sempre gli stessi disegni. Il primo è
una fila di banchi con un controllo fra l'uno e l'altro: più banchi ci sono in
fila, più occasioni ha il pezzo di rovinarsi, e il controllo non impedisce
l'errore, ma lo fa vedere subito, quando il pezzo si può ancora rifare. Il
secondo è un bivio all'ingresso, che manda le sedie a un banco e i tavoli a un
altro. Nel terzo
più artigiani lavorano insieme: quattro fanno nello stesso momento le quattro
gambe di un tavolo, oppure tre giudicano la stessa vernice e tengono il
giudizio della maggioranza. Il voto, però, serve poco se tutti hanno guardato
la vernice sotto la stessa luce sbagliata: in quel caso sbagliano insieme. Nel
quarto, davanti a un ordine grande, è un capobottega a decidere come dividerlo
e a chi affidarne le parti. L'ultimo è la coppia dell'artigiano e del
collaudatore, che si rimandano il pezzo finché non è a posto.

Quasi sempre, poi, le due cose convivono: il tabellone stabilisce la strada, e
dentro ogni banco l'artigiano decide come lavorare. Per uno sgabello il
tabellone non si disegna nemmeno, perché ogni freccia in più è una regola da
rispettare e un punto in cui si può sbagliare. E un tabellone comprato già
fatto, con frecce dappertutto, nasconde proprio quello che succede ai banchi.

`````

`````{tab} Superiore

Un workflow è un grafo $\mathcal{G} = (\mathcal{U}, \mathcal{A})$ di nodi e
archi, dotato di una funzione di transizione $\delta(u, S)$. Dati il nodo
corrente e lo stato, la funzione sceglie il nodo successivo fra quelli
raggiunti da un arco, $(u, \delta(u, S)) \in \mathcal{A}$, oppure la fine
dell'esecuzione. Un agente è il caso limite di un solo nodo che si ripete, in
cui l'azione e la decisione di fermarsi sono campionate dal modello,
$a_{k,t} \sim P_\theta(\cdot \mid C_{k,t})$, come nel ciclo
dell’{doc}`anatomia dell'harness <overview>`. In entrambi i casi $\delta$ è
codice, e a distinguerli sono chi scrive i campi che $\delta$ legge e quanto è
aperto lo spazio delle azioni. A scrivere i campi può essere il codice oppure
il modello, come nell'instradamento, che è un classificatore sugli ingressi, o
nell'agente, che scrive «fermati».

La differenza fra i due casi ha conseguenze quantificabili. In un workflow
aciclico, o con cicli che hanno un tetto, i percorsi possibili si possono
elencare, anche se il loro numero cresce in modo esponenziale con gli archi
condizionali. Ne segue che è possibile provarli uno per uno, e che il numero di
chiamate al modello è limitato, a patto che i nodi non contengano a loro volta
un agente. In un agente l'unico limite è il tetto ai passi del ciclo, e i
percorsi fino al tetto non si possono elencare, perché le azioni sono testo
libero. In entrambi i casi i nodi che chiamano un modello sono aleatori, quindi
l'affidabilità si stima campionando.

Per una catena di passi vale il calcolo del {doc}`loop engineering
</IngegneriaLLM/loop-engineering>`: se i passi sono indipendenti, la catena
riesce con probabilità pari al prodotto delle probabilità di riuscita dei
singoli passi, e un cancello trasforma un errore silenzioso in un errore
rilevato, dopo il quale il passo si può ritentare.

Consideriamo il voto fra $m$ esecuzioni, con due esiti possibili, $m$ dispari e
la stessa probabilità $q > 1/2$ che ciascuna esecuzione sia giusta. Se gli
errori sono indipendenti, la maggioranza ha ragione con una probabilità più
alta di quella di un'esecuzione sola: è il teorema di Condorcet, che il
{doc}`capitolo sui sistemi multi-agente
</SistemiMultiAgente/protocolli-e-consenso>` tratta per esteso. Con errori
correlati, invece, il voto può essere persino meno affidabile di un'esecuzione
sola, e le esecuzioni dello stesso modello sullo stesso ingresso tendono
proprio a sbagliare insieme.

In questi termini la regola di cominciare dal sistema più semplice si
interpreta così: ogni nodo e ogni arco in più sono, come ogni componente
dell'harness, un'ipotesi su che cosa il modello non sa fare da solo, e anche un
punto in più in cui il sistema può rompersi.

`````

## Il grafo come struttura dati

Per un lavoro lungo il grafo si compone di quattro elementi: i nodi, gli archi,
lo stato e il punto salvato. I nodi sono funzioni che leggono lo stato e
restituiscono un aggiornamento, non lo stato intero: così un nodo modifica
soltanto i campi di cui è responsabile, e non può rimettere per sbaglio un
valore vecchio negli altri. Gli archi possono essere fissi o condizionali. Un
arco condizionale esamina lo stato e sceglie il nodo successivo: è così che si
scrive un ciclo, come il ritorno dal collaudo alla costruzione, con un tetto ai
tentativi perché il ciclo abbia fine.

Lo stato è un insieme di campi, e ogni campo ha la sua **regola di fusione**,
cioè il modo in cui l'aggiornamento di un nodo si unisce al valore che il campo
aveva: una riga di registro si accoda alle precedenti, un incremento si somma
al valore del contatore, un esito sostituisce quello vecchio. La regola serve
perché, senza di essa, un nodo che restituisce la sua riga di registro
cancellerebbe tutte le righe precedenti.

L'ultimo elemento è il **punto salvato** (*checkpoint*). Dopo ogni passo lo
stato, insieme al nodo da cui ripartire, si scrive in un archivio sotto
l'identificativo del **filo di lavoro** (in inglese *thread*), cioè di una
singola esecuzione del grafo. Più fili possono essere in esecuzione
contemporaneamente, ciascuno con il proprio stato. Grazie ai punti salvati un
guasto non costringe a ricominciare da capo, e un filo che deve restare fermo
per ore in attesa di una persona nel frattempo non perde niente.

Un nodo può essere un passo di pochi secondi oppure una sessione intera, e la
granularità si sceglie in base a quanto costa rifare un nodo interrotto.

Su queste idee si reggono le librerie che costruiscono agenti in forma di
grafo, e che permettono anche rami paralleli, cioè più nodi attivi nello stesso
passo. In LangGraph, ad esempio, un componente detto *checkpointer* salva lo
stato del grafo a ogni passo sotto un identificativo di thread, e da quel
salvataggio il grafo riprende dopo un'interruzione o dopo un guasto. Se in un
passo alcuni nodi falliscono e altri no, le scritture dei nodi riusciti si
conservano, e alla ripresa quei nodi non si rieseguono
{cite}`langgraph2026checkpointers`.

Un motore minimo, scritto in Python senza librerie esterne, mostra tutto
questo su un lavoro di quattro nodi (pianifica, costruisci, collauda,
rilascia). Fra collaudo e costruzione c'è un ciclo, e il rilascio ai clienti è
segnato come irreversibile. Il motore simula anche un guasto: al primo
passaggio dal collaudo il nodo si interrompe, come farebbe una macchina che si
spegne. Alla ripresa il collaudo fallisce, il filo torna alla costruzione e il
secondo collaudo passa. A quel punto il filo si ferma davanti al rilascio, che
senza un'approvazione non parte. Il motore, quindi, lancia il filo tre volte,
come farebbe chi lo rimette in moto una volta dopo il guasto e un'altra dopo la
firma, e stampa che cosa succede a ogni corsa e, alla fine, il registro.

```python
# Un grafo minimo per un lavoro lungo. I nodi leggono lo stato e restituiscono
# un aggiornamento; ogni campo dello stato ha la sua regola di fusione.
FUSIONE = {
    "registro": lambda vecchio, nuovo: vecchio + nuovo,    # si accoda
    "tentativi": lambda vecchio, nuovo: vecchio + nuovo,   # si somma
    "esito": lambda vecchio, nuovo: nuovo,                 # si sostituisce
}

def fondi(stato, aggiornamento):
    nuovo = dict(stato)
    for campo, valore in aggiornamento.items():
        nuovo[campo] = FUSIONE[campo](stato[campo], valore)
    return nuovo

def pianifica(stato):
    return {"registro": ["piano: una voce, il totale del carrello"]}

def costruisci(stato):
    tentativo = stato["tentativi"] + 1
    return {"registro": [f"tentativo {tentativo} costruito"], "tentativi": 1}

guasti = {"collauda": 1}             # il primo collaudo si interrompe

def collauda(stato):
    if guasti["collauda"]:
        guasti["collauda"] -= 1
        raise RuntimeError("la macchina si è spenta")     # un guasto simulato
    tentativo = stato["tentativi"]
    esito = "passato" if tentativo >= 2 else "fallito"
    riga = f"collaudo del tentativo {tentativo}: {esito}"
    return {"esito": esito, "registro": [riga]}

def rilascia(stato):
    return {"registro": ["rilasciato ai clienti"]}

NODI = {"pianifica": pianifica, "costruisci": costruisci,
        "collauda": collauda, "rilascia": rilascia}
ARCHI = {"pianifica": "costruisci", "costruisci": "collauda", "rilascia": None}
TETTO = 3                            # tentativi al massimo, poi ci si ferma

def dopo_il_collaudo(stato):         # l'unico arco che dipende dallo stato
    if stato["esito"] == "passato":
        return "rilascia"
    return "costruisci" if stato["tentativi"] < TETTO else None

CONDIZIONALI = {"collauda": dopo_il_collaudo}
IRREVERSIBILI = {"rilascia"}         # prima di questi serve una persona

# I punti salvati, uno per filo di lavoro. Qui è un dizionario; in un harness
# vero è un file o un database, scritto prima di passare al nodo dopo.
archivio = {}

def esegui(filo, approvati=()):
    """Riprende il filo dall'ultimo punto salvato e va avanti finché può.
    `approvati` sono i nodi irreversibili che una persona ha approvato."""
    inizio = {"registro": [], "tentativi": 0, "esito": None}
    nodo, stato = archivio.get(filo, ("pianifica", inizio))
    fatti = []
    while nodo is not None:
        if nodo in IRREVERSIBILI:
            if nodo not in approvati:
                return fatti, f"fermo prima di «{nodo}»: serve un'approvazione"
            stato = fondi(stato, {"registro": [f"«{nodo}» approvato"]})
        try:
            aggiornamento = NODI[nodo](stato)
        except RuntimeError as guasto:
            return fatti, f"guasto in «{nodo}»: {guasto}"
        stato = fondi(stato, aggiornamento)
        esito = aggiornamento.get("esito")
        fatti.append(f"{nodo} ({esito})" if esito else nodo)
        if nodo in CONDIZIONALI:
            nodo = CONDIZIONALI[nodo](stato)
        else:
            nodo = ARCHI[nodo]
        archivio[filo] = (nodo, stato)        # salvato dopo ogni passo
    if stato["esito"] == "fallito":           # uscito dal ciclo per il tetto
        return fatti, f"fermo dopo {TETTO} tentativi: serve una persona"
    return fatti, "fine"

for corsa, approvati in [("prima corsa", ()), ("ripresa", ()),
                        ("dopo l'approvazione", ("rilascia",))]:
    fatti, motivo = esegui("ordine-17", approvati)
    print(f"{corsa}: {' -> '.join(fatti)}")
    print(f"   {motivo}")
    if corsa == "prima corsa":
        nodo, stato = archivio["ordine-17"]
        print(f"   punto salvato: si riparte da «{nodo}», "
              f"tentativi costruiti: {stato['tentativi']}")
print("registro del filo:")
for riga in archivio["ordine-17"][1]["registro"]:
    print(f"   {riga}")
```

```text
prima corsa: pianifica -> costruisci
   guasto in «collauda»: la macchina si è spenta
   punto salvato: si riparte da «collauda», tentativi costruiti: 1
ripresa: collauda (fallito) -> costruisci -> collauda (passato)
   fermo prima di «rilascia»: serve un'approvazione
dopo l'approvazione: rilascia
   fine
registro del filo:
   piano: una voce, il totale del carrello
   tentativo 1 costruito
   collaudo del tentativo 1: fallito
   tentativo 2 costruito
   collaudo del tentativo 2: passato
   «rilascia» approvato
   rilasciato ai clienti
```

Si noti che dopo il guasto il filo non riparte da capo. L'ultimo punto salvato
dice «ripartire dal collaudo, con un tentativo già costruito», quindi la
pianificazione e la costruzione non si rifanno. Il collaudo, però, si rifà,
perché il guasto lo aveva interrotto: un passo interrotto a metà si esegue di
nuovo per intero.

Il ciclo fra collaudo e costruzione si chiude al secondo tentativo. Poi il filo
si ferma da solo davanti al rilascio finché qualcuno non approva proprio quel
nodo, e l'approvazione compare nel registro. Il guasto, invece, nel registro
non compare, perché è avvenuto fra due punti salvati: lo vede soltanto chi
consulta il giornale degli eventi della {doc}`sezione sull'osservabilità
<quando-nessuno-guarda>`. La {numref}`fig-harness-grafo` mostra lo stesso filo
mentre attraversa il grafo.

```{figure} ../figures/harness-grafo.svg
:name: fig-harness-grafo
:alt: "Un grafo di quattro nodi in fila, pianifica, costruisci, collauda e rilascia, con un arco che dal collaudo torna alla costruzione, al massimo 3 tentativi, e una firma sull'arco che porta al rilascio, segnato come irreversibile. Un gettone percorre il grafo: pianifica, costruisci, poi al collaudo si spegne (una croce resta sul nodo); riparte dal collaudo, che fallisce, torna alla costruzione, il secondo collaudo passa, si ferma alla firma e infine arriva al rilascio. Sotto, una fila di 8 caselle riporta i passi nell'ordine: 6 passi salvati, il guasto e la firma."
:width: 95%

Il filo di lavoro attraversa il grafo: dopo il guasto nel collaudo riparte
dall'ultimo punto salvato, non da capo, torna una volta alla costruzione, e
dopo il collaudo passato si ferma alla firma finché qualcuno non approva il
rilascio. Sotto, i passi nell'ordine in cui il filo li ha fatti.
```

`````{tab} Elementare

Sul muro della bottega è appeso il tabellone, che è il grafo: ogni banco è un
nodo, ogni freccia un arco. La freccia che esce dal collaudo porta un cartello:
«se il pezzo non passa, torna alla costruzione; dopo tre volte ci si ferma e si
chiama il proprietario». Grazie al cartello il pezzo non gira in tondo per
sempre.

Ogni ordine porta con sé una scheda di stato. Su questa scheda ogni banco
scrive soltanto nelle colonne che lo riguardano, seguendo per ciascuna colonna
la sua regola: nelle note aggiunge una riga in fondo, nei tentativi aggiunge
uno al numero che c'è, nell'esito cancella il valore vecchio e scrive quello
nuovo. Così nessun banco cancella le righe scritte dagli altri; e nella
colonna dell'esito, dove ogni valore nuovo cancella il vecchio, scrive un solo
banco alla volta.

Dopo ogni banco si fotografa la scheda, annotando da quale banco si riparte.
È una foto piccola, della sola scheda, e non va confusa con quella di tutta la
bottega che si scatta la sera, cioè con il salvataggio nella storia.

Una sera salta la corrente mentre l'ordine è al collaudo. [La mattina nessuno
ricomincia dal disegno]{.pt-matita}: si prende l'ultima foto, che dice
«riprendere dal collaudo, un tentativo già costruito», e si riparte da lì. Il
collaudo interrotto, però, si rifà da capo, perché nessuno sa a che punto fosse
arrivato quando la luce è andata via. Se però la luce saltasse ogni volta al
collaudo, il cartello non servirebbe, perché un collaudo interrotto non conta
come tentativo: per questo si contano anche le ripartenze, e dopo un certo
numero si chiama il proprietario.

La scheda può anche sbagliare, e il caso più pericoloso è quello in cui la
luce salta mentre il camion parte. L'ultima foto è stata scattata prima, la
scheda dice ancora «da spedire», e chi riparte da quella foto spedirebbe il
mobile di nuovo. Per questo chi spedisce scrive sulla scheda il numero della
spedizione prima di chiamare il corriere. Il giorno dopo, invece di rispedire,
telefona al corriere e chiede se la spedizione con quel numero è già partita;
il corriere, dal canto suo, non accetta due ritiri con lo stesso numero.

Il banco della spedizione ha anche un'altra regola, che non riguarda i guasti:
lì l'ordine si ferma e aspetta la firma del proprietario, perché un mobile
spedito non torna indietro. Il proprietario non firma tutto: non ne avrebbe il
tempo. Firma dove gli sbagli, contando anche quanto spesso capitano,
costerebbero più del tempo che gli serve per controllare, e quasi sempre si
tratta dei banchi in cui a uno sbaglio non si può più rimediare.

Infine, il collaudatore lavora a un banco suo. Ha davanti il mobile e il foglio
delle prove concordate, ma la colonna delle note di chi ha costruito il mobile
è coperta, così non eredita i ragionamenti del costruttore. Alcune idee del
costruttore, però, gli arrivano lo stesso: dalla stessa scuola, dal mobile e
dal foglio delle prove, che il costruttore ha proposto.

`````

`````{tab} Superiore

Fissiamo la semantica del passo e quella della ripresa. Lo stato è un insieme
di campi, $S = (S^{(1)}, \dots, S^{(J)})$, e ogni campo ha un'operazione di
fusione $\mathrm{fondi}_j$. Un nodo $u$ restituisce un aggiornamento parziale
$\mathrm{agg}_u(S)$, cioè un valore per una parte dei campi, e il passo è
definito da

$$
S_{t+1} = \mathrm{fondi}\big(S_t,\, \mathrm{agg}_{u_t}(S_t)\big), \qquad
u_{t+1} = \delta(u_t, S_{t+1}),
$$

dove la fusione si applica campo per campo. Dopo il passo si scrive il punto
salvato $(u_{t+1}, S_{t+1})$ sotto l'identificativo del filo.

Con i rami paralleli il passo ha un insieme di nodi attivi $\mathcal{U}_t$: gli
aggiornamenti di tutti i nodi attivi si fondono, e $\delta$ restituisce
l'insieme dei successori. È il *super-step* di LangGraph. Perché il risultato
non dipenda dall'ordine in cui arrivano gli aggiornamenti, basta che questi
commutino, e ciò avviene se $\mathrm{fondi}_j$ è associativa e commutativa,
come la somma. La concatenazione delle liste, come quella del registro, è
associativa ma non commutativa, quindi i rami si fondono in un ordine fissato.
La sostituzione, quando due rami scrivono lo stesso campo, non è ammessa, e
LangGraph la rifiuta.

[La ripresa dopo un guasto riparte dall'ultimo punto salvato]{.pt-matita}, e dà
al nodo che era in corso una semantica **almeno una volta** (*at-least-once*):
se il nodo si è interrotto dopo aver prodotto un effetto esterno, ma prima che
il punto fosse scritto, alla ripresa produce l'effetto di nuovo. Questa
semantica vale a una condizione: il punto deve essere scritto in un archivio
durevole e in modo sincrono, prima di passare al nodo successivo. Un dizionario
in memoria, come quello del motore, sparisce insieme al processo.

Una semantica **esattamente una volta** (*exactly-once*) per gli effetti
esterni richiede qualcosa in più da parte di chi li riceve. Si possono usare
nodi idempotenti, tali che eseguirli due volte equivalga a eseguirli una volta
sola: è la proprietà che si chiede agli {doc}`strumenti <gli-strumenti>`. In
alternativa si ricorre a una chiave d'idempotenza derivata dal filo e dal
passo: il servizio esterno la usa per riconoscere la ripetizione e la conserva
per un tempo limitato, quindi una ripresa molto tardiva può arrivare quando la
chiave non c'è più. Infine si può scrivere nello stato, prima dell'effetto,
un'intenzione con un identificativo, che alla ripresa si confronta con lo stato
del servizio esterno. Osserviamo che l'intenzione da sola dice soltanto che
l'effetto forse c'è stato.

Resta poi il problema dell'ambiente: il nodo che lavora sui file modifica il
disco, che il punto salvato non contiene. Alla ripresa lo stato è quello di
prima, mentre i file no. È un'altra ragione per riportare i file al commit
dell'ultimo punto salvato, come nel passaggio di consegne.

La terminazione di un grafo con cicli si garantisce con una variante, cioè una
quantità intera, limitata dal basso, che decresce a ogni iterazione. Nel motore
la variante è $\text{TETTO} - \text{tentativi}$, come il tetto del ciclo nel
loop engineering. A farla scendere è però il nodo `costruisci`, che a ogni
passaggio aggiunge uno al contatore: se smettesse di farlo, il ciclo non
avrebbe più un limite. In un harness vero conviene quindi che a contare sia il
motore, e che i nodi non possano scrivere quel campo. La variante non copre le
riprese: un guasto che si ripete sempre fa ripartire il filo senza che la
variante scenda, quindi serve un tetto anche ai tentativi per nodo.

Un nodo irreversibile si comporta come un nodo il cui ingresso arriva
dall'esterno: il grafo scrive il punto salvato, si ferma, e riprende quando
c'è l'approvazione di quel nodo, in quel filo. In altri termini, la persona che
approva entra nel grafo come un nodo, con una latenza che può arrivare a ore e
una capacità limitata.

Nel progetto di Lopopolo, ad esempio, man mano che cresceva il ritmo di
produzione del codice, il collo di bottiglia è diventato proprio la capacità
delle persone di controllare {cite}`lopopolo2026harness`. Le interruzioni per
l'approvazione vanno allora collocate dove conviene revisionare, cioè dove vale
la condizione del loop engineering, $c_{\text{rev}} < p_{\text{err}}\,
c_{\text{err}}$, in cui $c_{\text{err}}$ è il danno dell'errore lasciato
passare, che è tutto il danno se l'effetto non si può disfare. Con una capacità
finita, inoltre, le interruzioni si assegnano in ordine di $p_{\text{err}}\,
c_{\text{err}} / c_{\text{rev}}$, dal valore più alto.

Infine, consideriamo un nodo di verifica con un contesto proprio, montato con
le istruzioni e il catalogo degli strumenti del valutatore, con l'artefatto e
con il contratto: $C_{\text{val}} = \mathrm{monta}(I_{\text{val}},
\mathcal{T}_{\text{val}}, \text{artefatto}, \text{contratto})$. Un nodo così
non dipende dalla cronologia di chi ha costruito: è l'isolamento del
{doc}`context engineering
</IngegneriaLLM/context-engineering>`. Le convinzioni che passano per altre
vie, però, restano: dai pesi, se il modello è lo stesso; dall'artefatto
stesso; dal contratto, perché in Rajasekaran a proporlo è chi costruisce.

`````

Il grafo non rende il modello più capace: organizza ciò che sta attorno al
modello in un disegno che si può leggere e provare, e da cui il lavoro riprende
dopo un guasto. In un harness, inoltre, lo stato del grafo non sostituisce lo
stato persistente delle sessioni: il registro e gli esiti sono campi dello
stato del grafo, mentre il commit è un effetto esterno, e come tale va trattato
alla ripresa.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Certi lavori seguono una strada scritta sul tabellone (il grafo); in altri è
  l'artigiano a decidere la strada, un passo alla volta (l'agente). Quasi
  sempre le due cose convivono, e il tabellone giusto è il più semplice che
  basta al lavoro.
- Sul tabellone una freccia può tornare indietro (dal collaudo alla
  costruzione), ma con un limite ai tentativi, superato il quale si chiama una
  persona; e un limite serve anche alle ripartenze dopo un guasto.
- La scheda di stato ha una regola per ogni colonna (aggiungere, sommare,
  sostituire), e ogni banco scrive solo nelle sue colonne. Dopo ogni banco la
  scheda si fotografa: dopo un guasto si riparte dall'ultima foto, il punto
  salvato, e non da capo.
- Il banco interrotto si rifà da capo: per questo, prima di rifare un lavoro
  che non si può fare due volte, si chiede a chi lo riceve se è già stato
  fatto.
- Prima di ciò che non si può disfare, come una spedizione, serve la firma per
  quel banco; e la firma va dove gli sbagli, contando quanto spesso capitano,
  costerebbero più del tempo che chi firma impiega a controllare.
- Il collaudatore lavora a un banco suo, senza gli appunti di chi ha
  costruito; ma alcune idee del costruttore gli arrivano lo stesso, dalla
  stessa scuola, dal mobile e dal foglio delle prove.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Workflow e agenti {cite}`schluntz2024agents`: in entrambi la transizione è
  codice, e cambia chi scrive i campi che essa legge. Ogni nodo in più è
  un'ipotesi su che cosa il modello non sa fare da solo.
- Il grafo: nodi come aggiornamenti parziali, archi fissi o condizionali,
  una fusione per campo (con rami paralleli, aggiornamenti che commutano),
  punto salvato dopo ogni passo sotto un identificativo di filo
  {cite}`langgraph2026checkpointers`.
- La ripresa dà al nodo interrotto una semantica almeno una volta, se il punto
  si scrive in modo durevole e sincrono; la semantica esattamente una volta
  richiede nodi idempotenti, una chiave d'idempotenza o un'intenzione
  confrontata con lo stato del servizio esterno.
- La terminazione si garantisce con una variante, che conviene far aggiornare
  al motore e non ai nodi, più un tetto alle riprese; i nodi irreversibili
  aspettano un'approvazione legata a quel nodo, da collocare dove
  $c_{\text{rev}} < p_{\text{err}}\, c_{\text{err}}$.
- Un nodo di verifica con un contesto proprio non eredita la cronologia di chi
  ha costruito; restano le convinzioni che passano dai pesi, dall'artefatto e
  dal contratto.
```

`````

Finora a scrivere e misurare ogni componente dell'harness, dalle istruzioni al
grafo, è stata una persona. Ma può scriverlo anche un programma, che lo prova e
lo modifica: è {doc}`l'harness che si riscrive <l-harness-che-si-riscrive>`.
